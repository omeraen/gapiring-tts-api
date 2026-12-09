"""Static FP32 KV cache and CUDA Graph replay for Gapiring Large v2.

All model operators are executed by ONNX Runtime. The small CUDA API adapter
below only establishes a shared stream and moves data between ORT buffers.
The engine (including destruction) is owned by one inference thread.
"""

from __future__ import annotations

import ctypes
import json
import logging
import threading
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from gapiring.engine import PocketONNX
from tokenizers import Tokenizer

from ._cuda import CPU_PROVIDER, CUDA_DEVICE_ID, CUDA_PROVIDER, require_cuda
from ._cuda_io import BoundSession, CudaLatentBuffer
from .config import MODEL_REVISION
from .onnx_graph import prepare_optimized_models

logger = logging.getLogger("uvicorn.error").getChild(__name__)

ValidatedContext = tuple[tuple[int, ...], int, int]  # ids, max_gen, required

# The API splits text into at most 200 characters. Even the tokenizer's UTF-8
# byte fallback (four IDs per code point) fits the final capacity: voice + text
# + max_gen, computed using the original bundle's generation limit.
# Each graph ID has its own fixed addresses; ORT 1.32's CUDA EP cannot release
# a captured graph individually. Only allocate a bucket when first needed.
CACHE_CAPACITIES = (256, 1024, 2048, 8192)
MAX_CACHE_CAPACITY = CACHE_CAPACITIES[-1]
PREFILL_CHUNK = 128

# These are the profiled shape/scalar-control nodes of the two attention
# layers in the pinned, unmodified Mimi graph, not arbitrary CPU arithmetic.
# For example, Add_4 updates an int64 position, while Add_6 is a model
# operation and must stay on CUDA. Text, Main and Flow require all CUDA nodes.
_MIMI_CPU_SHAPE_NAMES = {
    "Gather": {"Gather", "Gather_1", "Gather_2", "Gather_3", "Gather_4", "Gather_5",
               "Gather_6", "Gather_11"},
    "Unsqueeze": {f"Unsqueeze_{i}" for i in (9, 16, 18, 19, 20, 21, 26, 27)},
    "Concat": {"Concat", "Concat_2", "Concat_5", "Concat_6", "Concat_9"},
    "Cast": {f"Cast_{i}" for i in (3, 4, 5, 16)},
    "Div": {"Div", "Div_1"},
    "Sqrt": {"Sqrt", "Sqrt_2"},
    "Add": {"Add_4"},
    "Reciprocal": {"Reciprocal"},
    "Mul": {"Mul"},
    "Sub": {"Sub_2"},
    "Slice": {"Slice_2"},
}


def _is_mimi_cpu_shape_node(node) -> bool:
    prefix = "/decoder_transformer/transformer/layers."
    for layer in (0, 1):
        attention = f"{prefix}{layer}/self_attn/"
        if node.name.startswith(attention):
            return node.name[len(attention):] in _MIMI_CPU_SHAPE_NAMES.get(node.op_type, set())
    # ORT creates these Gather nodes to construct reshape dimensions.
    return node.op_type == "Gather" and (
        node.name == "Gather"
        or node.name.startswith("Gather_token_") and node.name.removeprefix("Gather_token_").isdigit()
    )


def _gpu_value(shape: tuple[int, ...], dtype=np.float32) -> ort.OrtValue:
    return ort.OrtValue.ortvalue_from_shape_and_type(shape, dtype, "cuda", CUDA_DEVICE_ID)


class _CudaStream:
    """A shared CUDA stream for ORT sessions; no custom compute kernels."""

    _H2D, _D2H, _D2D = 1, 2, 3

    def __init__(self) -> None:
        self._cuda = require_cuda()
        ptr, size, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        # Use a nonblocking stream whose ordering is explicit; never assume
        # implicit synchronization with the default stream.
        signatures = {
            "cudaSetDevice": [integer],
            "cudaStreamCreateWithFlags": [ctypes.POINTER(ptr), ctypes.c_uint],
            "cudaStreamDestroy": [ptr],
            "cudaStreamSynchronize": [ptr],
            "cudaMemsetAsync": [ptr, integer, size, ptr],
            "cudaMemcpyAsync": [ptr, ptr, size, integer, ptr],
            "cudaMemcpy2DAsync": [ptr, size, ptr, size, size, size, integer, ptr],
        }
        for name, args in signatures.items():
            function = getattr(self._cuda, name)
            function.argtypes = args
            function.restype = integer
        self._cuda.cudaGetErrorString.argtypes = [integer]
        self._cuda.cudaGetErrorString.restype = ctypes.c_char_p
        self._handle = ptr()
        self._check(self._cuda.cudaSetDevice(CUDA_DEVICE_ID), "cudaSetDevice")
        self._check(
            self._cuda.cudaStreamCreateWithFlags(ctypes.byref(self._handle), 1),
            "cudaStreamCreateWithFlags",
        )

    @property
    def address(self) -> int:
        assert self._handle.value is not None
        return self._handle.value

    def _check(self, status: int, operation: str) -> None:
        if status:
            message = self._cuda.cudaGetErrorString(status)
            detail = message.decode(errors="replace") if message else "unknown CUDA error"
            raise RuntimeError(f"{operation} failed ({status}): {detail}")

    def synchronize(self) -> None:
        self._check(self._cuda.cudaStreamSynchronize(self._handle), "cudaStreamSynchronize")

    def zero(self, value: ort.OrtValue) -> None:
        self._check(
            self._cuda.cudaMemsetAsync(value.data_ptr(), 0, value.tensor_size_in_bytes(), self._handle),
            "cudaMemsetAsync",
        )

    def _copy(self, dst: int, src: int, size: int, kind: int) -> None:
        self._check(self._cuda.cudaMemcpyAsync(dst, src, size, kind, self._handle), "cudaMemcpyAsync")

    def upload(self, dst: ort.OrtValue, host: np.ndarray) -> None:
        # Caller retains the host allocation until the next stream sync.
        if not host.flags.c_contiguous or host.nbytes != dst.tensor_size_in_bytes():
            raise ValueError("CUDA upload requires a contiguous, exactly-sized host array")
        self._copy(dst.data_ptr(), host.ctypes.data, host.nbytes, self._H2D)

    def download(self, host: np.ndarray, src: ort.OrtValue) -> None:
        if not host.flags.c_contiguous or host.nbytes != src.tensor_size_in_bytes():
            raise ValueError("CUDA download requires a contiguous, exactly-sized host array")
        self._copy(host.ctypes.data, src.data_ptr(), host.nbytes, self._D2H)

    def copy(self, dst: int, src: int, size: int) -> None:
        self._copy(dst, src, size, self._D2D)

    def copy_prefix(self, dst: int, dst_pitch: int, src: int, src_pitch: int, width: int, heads: int) -> None:
        """Copy only the valid positions of a head-major K/V tensor."""
        if not 0 <= width <= min(dst_pitch, src_pitch):
            raise ValueError("K/V prefix exceeds its buffer")
        self._check(
            self._cuda.cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, heads, self._D2D, self._handle),
            "cudaMemcpy2DAsync (voice prefix)",
        )

    def close(self) -> None:
        if self._handle.value:
            self._check(self._cuda.cudaStreamDestroy(self._handle), "cudaStreamDestroy")
            self._handle = ctypes.c_void_p()


def _cuda_session(
    path: Path,
    stream: _CudaStream,
    threads: int,
    *,
    graph: bool = False,
    allow_mimi_shape_ops: bool = False,
    profile_dir: Path | None = None,
) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    if not allow_mimi_shape_ops:
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if profile_dir is not None:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_dir / path.stem)
        # Native CUDA Graph capture / replay diagnostics are emitted by ORT.
        options.log_severity_level = 1

    provider_options = {
        "device_id": CUDA_DEVICE_ID,
        "use_tf32": 0,
        "enable_cuda_graph": int(graph),
        "user_compute_stream": stream.address,
    }
    providers = [(CUDA_PROVIDER, provider_options)]
    if allow_mimi_shape_ops:
        providers.append(CPU_PROVIDER)
    session = ort.InferenceSession(str(path), options, providers=providers, enable_fallback=False)
    try:
        actual_options = session.get_provider_options().get(CUDA_PROVIDER, {})
        if session.get_providers() not in ([CUDA_PROVIDER], [CUDA_PROVIDER, CPU_PROVIDER]):
            raise RuntimeError(f"{path.name}: CUDA EP is not active")
        for key in ("device_id", "use_tf32", "enable_cuda_graph"):
            if actual_options.get(key) != str(provider_options[key]):
                raise RuntimeError(f"{path.name}: unexpected CUDA option {key}={actual_options.get(key)!r}")
        if actual_options.get("has_user_compute_stream") != "1":
            raise RuntimeError(f"{path.name}: expected the shared CUDA stream")

        cuda_nodes = 0
        cpu_nodes = 0
        for subgraph in session.get_provider_graph_assignment_info():
            nodes = subgraph.get_nodes()
            if subgraph.ep_name == CUDA_PROVIDER:
                cuda_nodes += len(nodes)
            elif subgraph.ep_name == CPU_PROVIDER and allow_mimi_shape_ops:
                cpu_nodes += len(nodes)
                unexpected = [node.name for node in nodes if not _is_mimi_cpu_shape_node(node)]
                if unexpected:
                    raise RuntimeError(f"{path.name}: unexpected CPU compute nodes: {unexpected}")
            elif nodes:
                raise RuntimeError(f"{path.name}: unexpected {subgraph.ep_name} assignments")
        if not cuda_nodes:
            raise RuntimeError(f"{path.name}: no model operators assigned to CUDA")
        logger.info(
            "%s: CUDA nodes=%d, CPU shape nodes=%d, CUDA graph=%s, use_tf32=0",
            path.name, cuda_nodes, cpu_nodes, graph,
        )
        return session
    except BaseException:
        del session
        raise


def _run_options(graph_id: int, *, asynchronous: bool = False) -> ort.RunOptions:
    options = ort.RunOptions()
    options.add_run_config_entry("gpu_graph_id", str(graph_id))
    if asynchronous:
        options.add_run_config_entry("disable_synchronize_execution_providers", "1")
    return options


@dataclass(frozen=True)
class _VoicePrefix:
    length: int
    values: tuple[ort.OrtValue, ...]


class _CacheBucket:
    """A lifetime-stable allocation, with input/output aliases for all K/Vs."""

    def __init__(
        self,
        capacity: int,
        manifest: tuple[dict, ...],
        heads: int,
        head_size: int,
    ) -> None:
        self.capacity = capacity
        self.shape = (1, heads, capacity, head_size)
        self.pitch = capacity * head_size * 4
        self._bytes_per_tensor = heads * self.pitch
        # One allocation lets a reset clear all layers in one memset. Each
        # ONNX K/V input and its matching output bind to the same region.
        self.owner = _gpu_value((len(manifest), *self.shape))
        start = self.owner.data_ptr()
        self.pointers = tuple(start + i * self._bytes_per_tensor for i in range(len(manifest)))
        self.position = 0
        self.binding: ort.IOBinding | None = None
        self.run_options = _run_options(capacity, asynchronous=True)

    def check_space(self, count: int) -> None:
        if count < 1 or self.position < 0 or self.position + count > self.capacity:
            raise ValueError(
                f"K/V cache overflow: position {self.position} + {count} frames "
                f"exceeds capacity {self.capacity}"
            )


class CudaGraphPocketONNX:
    # Reuse only the upstream tokenizer and state initialization helpers.
    # No inherited inference methods or sessions from PocketONNX.
    tokens = PocketONNX.tokens
    _init = staticmethod(PocketONNX._init)

    def __init__(
        self,
        bundle: str | Path,
        threads: int = 2,
        *,
        profile_dir: str | Path | None = None,
    ) -> None:
        self.dir = Path(bundle)
        self.meta = json.loads((self.dir / "bundle.json").read_text())
        self.normalize = None  # Normalization is handled by the HTTP layer.
        self.tok = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        self.ldim = self.meta["latent_dim"]
        self.dim = self.meta["conditioning_dim"]
        self._manifest = tuple(item for item in self.meta["flow_lm_state_manifest"] if item["key"] in ("k", "v"))
        self._heads, self._head_size = self._manifest[0]["shape"][1::2]
        self._owner_thread = threading.get_ident()
        self._closed = False
        self._active = False
        self._profile_dir = Path(profile_dir) if profile_dir is not None else None
        if self._profile_dir is not None:
            self._profile_dir.mkdir(parents=True, exist_ok=True)
        self.profiles: dict[str, Path] = {}
        self.trace_hook: Callable[[np.ndarray, float, np.ndarray | None], None] | None = None
        self.voices: dict[str, _VoicePrefix] = {}
        self._buckets: dict[int, _CacheBucket] = {}
        transformed = prepare_optimized_models(self.dir, revision=MODEL_REVISION)
        self._stream = _CudaStream()
        try:
            self.text_cond = _cuda_session(self.dir / "text_conditioner.onnx", self._stream, threads,
                                           profile_dir=self._profile_dir)
            self.main = _cuda_session(transformed / "flow_lm_main.onnx", self._stream, threads,
                                      graph=True, profile_dir=self._profile_dir)
            self.flow = _cuda_session(transformed / "flow_lm_flow.onnx", self._stream, threads,
                                      graph=True, profile_dir=self._profile_dir)
            self.dec = _cuda_session(self.dir / "mimi_decoder.onnx", self._stream, threads,
                                     allow_mimi_shape_ops=True, profile_dir=self._profile_dir)
            self._text = BoundSession(self.text_cond, "token_ids", "text_embeddings")
            self._decoder = BoundSession(self.dec, "latent", "audio", manifest=self.meta["mimi_state_manifest"])
            self._check_contracts()

            self._sequence = _gpu_value((1, 1, self.ldim))
            self._empty_sequence = _gpu_value((1, 0, self.ldim))
            self._empty_text = _gpu_value((1, 0, self.dim))
            self._conditioning = _gpu_value((1, self.dim))
            self._eos = _gpu_value((1, 1))
            self._position = _gpu_value((1,), np.int64)
            self._next_position = _gpu_value((1,), np.int64)
            self._decode_offsets = ort.OrtValue.ortvalue_from_numpy(
                np.zeros((1, 1), np.int64), "cuda", CUDA_DEVICE_ID,
            )
            self._noise = _gpu_value((1, self.ldim))
            self._bos_host = np.full((1, 1, self.ldim), np.nan, np.float32)
            self._host_position = np.zeros((1,), np.int64)
            self._eos_host = np.empty((1, 1), np.float32)
            self._noise_host = np.empty((1, self.ldim), np.float32)
            self._prefill_options = _run_options(-1)

            # Flow output aliases the next Main input with a different shape.
            self._flow_binding = self.flow.io_binding()
            self._flow_binding.bind_ortvalue_input("c", self._conditioning)
            self._flow_binding.bind_ortvalue_input("x", self._noise)
            self._flow_binding.bind_output("latent", "cuda", CUDA_DEVICE_ID, np.float32,
                                           (1, self.ldim), self._sequence.data_ptr())
            self._flow_options = _run_options(0, asynchronous=True)
            self._latent_buffer = CudaLatentBuffer(3, self.ldim)
        except BaseException:
            try:
                self.close()
            except Exception:
                logger.exception("Error releasing a partially initialized CUDA engine")
            raise

    def _check_thread(self) -> None:
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("CUDA Graph inference must run on its owning thread")

    def _check_open(self) -> None:
        self._check_thread()
        if self._closed:
            raise RuntimeError("CUDA Graph engine is closed")

    def _check_contracts(self) -> None:
        # Names and memory placement are part of the transformer conversion
        # contract; fail instead of silently copying buffers to CPU.
        main_inputs = {"sequence", "text_embeddings", "position", "query_offsets"}
        main_inputs.update(item["input_name"] for item in self._manifest)
        main_outputs = {"conditioning", "eos_logit", "out_position"}
        main_outputs.update(item["output_name"] for item in self._manifest)
        for session, inputs, outputs in (
            (self.main, main_inputs, main_outputs),
            (self.flow, {"c", "x"}, {"latent"}),
        ):
            try:
                in_args, out_args = session.get_inputs(), session.get_outputs()
                if {value.name for value in in_args} != inputs:
                    raise RuntimeError("Unexpected static CUDA graph inputs")
                if {value.name for value in out_args} != outputs:
                    raise RuntimeError("Unexpected static CUDA graph outputs")
                for value in (*in_args, *out_args):
                    dtype = "tensor(int64)" if value.name in {"position", "query_offsets", "out_position"} else "tensor(float)"
                    if value.type != dtype:
                        raise RuntimeError(f"Unexpected static CUDA graph dtype: {value.name}={value.type}")
                for info in (*session.get_input_memory_infos(), *session.get_output_memory_infos()):
                    if info.name != "Cuda" or info.device_id != CUDA_DEVICE_ID:
                        raise RuntimeError("Static CUDA graph I/O must stay on CUDA")
            finally:
                # A failed constructor's traceback must not retain a CUDA
                # session after the shared compute stream is destroyed.
                del session
        if self._decoder.input_devices["latent"] != "cuda":
            raise RuntimeError("Mimi's latent input must stay on CUDA")
        mimi_outputs = dict(zip((value.name for value in self.dec.get_outputs()),
                                self.dec.get_output_memory_infos(), strict=True))
        if mimi_outputs["audio"].name != "Cuda" or mimi_outputs["audio"].device_id != CUDA_DEVICE_ID:
            raise RuntimeError("Mimi must produce audio on CUDA")

    def _request_limits(self, ids: Sequence[int], voice: str) -> tuple[int, int]:
        if not ids:
            raise ValueError("Text produced no tokens")
        meta = self.meta
        voice_len = meta["voice_shapes"][voice][1]
        max_gen = int((len(ids) / meta["tokens_per_second_estimate"] + meta["gen_seconds_padding"])
                      * meta["frame_rate"])
        required = voice_len + len(ids) + max_gen
        if required > MAX_CACHE_CAPACITY:
            raise ValueError(
                f"Required K/V context is {required} positions (voice, text and generation); "
                f"maximum is {MAX_CACHE_CAPACITY}"
            )
        return max_gen, required

    def validate_context(self, text: str, tags: str, voice: str) -> ValidatedContext:
        """Pure tokenizer preflight (no CUDA work); retain the result for synthesis."""
        ids = tuple(self.tokens(text, tags))
        return ids, *self._request_limits(ids, voice)

    def _cache_for(self, required: int) -> _CacheBucket:
        capacity = next((size for size in CACHE_CAPACITIES if required <= size), None)
        if capacity is None:
            raise ValueError(f"Required K/V context {required} exceeds {MAX_CACHE_CAPACITY}")
        if capacity not in self._buckets:
            cache = _CacheBucket(capacity, self._manifest, self._heads, self._head_size)
            self._buckets[capacity] = cache
            logger.info("Allocated static K/V cache: %d positions (%.1f MiB)",
                        capacity, cache.owner.tensor_size_in_bytes() / 2**20)
        return self._buckets[capacity]

    @property
    def cache_capacities(self) -> tuple[int, ...]:
        return tuple(sorted(self._buckets))

    def _set_position(self, cache: _CacheBucket, position: int) -> None:
        if not 0 <= position <= cache.capacity:
            raise ValueError("Position is outside the K/V cache")
        # Host value mirrors the device counter solely for boundary checks.
        self._host_position[0] = position
        self._stream.upload(self._position, self._host_position)
        cache.position = position

    def _advance(self, cache: _CacheBucket, count: int) -> None:
        # Output is separate from input so no early GPU write can race RoPE or
        # TensorScatter's consumers. Move just one int64 between fixed buffers.
        self._stream.copy(self._position.data_ptr(), self._next_position.data_ptr(), 8)
        cache.position += count

    def _reset(self, cache: _CacheBucket, prefix: _VoicePrefix | None = None) -> None:
        # Reset invalid slots too: masked NaN/Inf from an aborted or erroneous
        # previous request must never contaminate a new attention calculation.
        self._stream.zero(cache.owner)
        if prefix is None:
            self._set_position(cache, 0)
            return
        if prefix.length > cache.capacity:
            raise ValueError("Voice prefix does not fit in the K/V cache")
        width = prefix.length * self._head_size * 4
        for dst, src in zip(cache.pointers, prefix.values, strict=True):
            self._stream.copy_prefix(dst, cache.pitch, src.data_ptr(), width, width, self._heads)
        self._set_position(cache, prefix.length)

    def _bind_main(
        self,
        cache: _CacheBucket,
        *,
        decode: bool,
        embeddings: ort.OrtValue | None = None,
        start: int = 0,
        count: int = 1,
        offsets: ort.OrtValue | None = None,
    ) -> ort.IOBinding:
        binding = self.main.io_binding()
        binding.bind_ortvalue_input("sequence", self._sequence if decode else self._empty_sequence)
        if decode:
            binding.bind_ortvalue_input("text_embeddings", self._empty_text)
        else:
            assert embeddings is not None and offsets is not None
            binding.bind_input("text_embeddings", "cuda", CUDA_DEVICE_ID, np.float32,
                               (1, count, self.dim), embeddings.data_ptr() + start * self.dim * 4)
        binding.bind_ortvalue_input("position", self._position)
        binding.bind_ortvalue_input("query_offsets", self._decode_offsets if decode else offsets)
        binding.bind_ortvalue_output("conditioning", self._conditioning)
        binding.bind_ortvalue_output("eos_logit", self._eos)
        binding.bind_ortvalue_output("out_position", self._next_position)
        for item, ptr in zip(self._manifest, cache.pointers, strict=True):
            binding.bind_input(item["input_name"], "cuda", CUDA_DEVICE_ID, np.float32, cache.shape, ptr)
            binding.bind_output(item["output_name"], "cuda", CUDA_DEVICE_ID, np.float32, cache.shape, ptr)
        return binding

    def _prefill_embeddings(self, cache: _CacheBucket, embeddings: ort.OrtValue) -> None:
        batch, length, dim = embeddings.shape()
        if batch != 1 or dim != self.dim:
            raise ValueError("Invalid prefill embedding shape")
        cache.check_space(length)
        # Bound prefill workspace for unusually long byte-fallback prompts.
        # A causal layer has identical context when processing consecutive
        # chunks; text-only conditioning/EOS outputs are not sampled.
        for start in range(0, length, PREFILL_CHUNK):
            count = min(PREFILL_CHUNK, length - start)
            offsets = ort.OrtValue.ortvalue_from_numpy(
                np.arange(count, dtype=np.int64).reshape(1, count), "cuda", CUDA_DEVICE_ID,
            )
            binding = self._bind_main(cache, decode=False, embeddings=embeddings,
                                      start=start, count=count, offsets=offsets)
            # ORT synchronizes on success; on failure, wait before releasing temporary buffers.
            try:
                self.main.run_with_iobinding(binding, self._prefill_options)
            except BaseException:
                self._stream.synchronize()
                raise
            self._advance(cache, count)

    def voice_state(self, voice: str) -> _VoicePrefix:
        self._check_open()
        if voice not in self.voices:
            embedding = np.ascontiguousarray(np.load(self.dir / "voices" / f"{voice}.npy"), dtype=np.float32)
            length = self.meta["voice_shapes"][voice][1]
            if embedding.shape != (1, length, self.dim):
                raise ValueError("Invalid voice embedding shape")
            cache = self._cache_for(length)
            self._reset(cache)
            device_embedding = ort.OrtValue.ortvalue_from_numpy(embedding, "cuda", CUDA_DEVICE_ID)
            self._prefill_embeddings(cache, device_embedding)
            # Save only the small, immutable voice prefix; no full cache copy.
            values = tuple(_gpu_value((1, self._heads, length, self._head_size)) for _ in self._manifest)
            width = length * self._head_size * 4
            try:
                for dst, src in zip(values, cache.pointers, strict=True):
                    self._stream.copy_prefix(dst.data_ptr(), width, src, cache.pitch, width, self._heads)
            finally:
                # Prefix allocations must survive queued copies, including
                # the case where an earlier copy succeeded and a later one failed.
                self._stream.synchronize()
            self.voices[voice] = _VoicePrefix(length, values)
        return self.voices[voice]

    def _prefill_request(self, ids: Sequence[int], voice: str, required: int) -> _CacheBucket:
        prefix = self.voice_state(voice)
        cache = self._cache_for(required)
        self._reset(cache, prefix)
        embedding = self._text.run(np.array([ids], np.int64))[0]
        self._prefill_embeddings(cache, embedding)
        self._stream.upload(self._sequence, self._bos_host)
        return cache

    def _decode_step(self, cache: _CacheBucket) -> float:
        cache.check_space(1)
        if cache.binding is None:
            # Never rebind a captured graph. All subsequent decode steps use
            # these exact addresses; prefill uses its own uncaptured binding.
            cache.binding = self._bind_main(cache, decode=True)
        self.main.run_with_iobinding(cache.binding, cache.run_options)
        self._advance(cache, 1)
        # EOS is the only value the CPU needs from the transformer each step.
        self._stream.download(self._eos_host, self._eos)
        self._stream.synchronize()
        return float(self._eos_host[0, 0])

    def _sample(self, noise: np.ndarray) -> None:
        # Keep NumPy's exact RNG stream and FP32 rounding. This small upload
        # and fused Flow run are ordered on the same stream as the next Main.
        np.copyto(self._noise_host, noise)
        self._stream.upload(self._noise, self._noise_host)
        self.flow.run_with_iobinding(self._flow_binding, self._flow_options)

    def _trace(self, eos: float, *, sampled: bool) -> None:
        if self.trace_hook is not None:
            self._stream.synchronize()
            self.trace_hook(
                self._conditioning.numpy(), eos,
                self._sequence.numpy().reshape(1, self.ldim) if sampled else None,
            )

    def stream(
        self,
        text: str,
        tags: str,
        voice: str,
        seed: int = 0,
        temperature: float | None = None,
        *,
        context: ValidatedContext | None = None,
    ) -> Generator[np.ndarray, None, None]:
        """PocketONNX synthesis semantics; reuse a validated context for the same inputs if supplied."""
        self._check_open()
        if self._active:
            raise RuntimeError("Concurrent CUDA Graph streams are not allowed")
        self._active = True
        try:
            meta = self.meta
            rng = np.random.default_rng(seed)
            std = float(np.sqrt(meta["temperature"] if temperature is None else temperature))
            ids, max_gen, required = context or self.validate_context(text, tags, voice)
            cache = self._prefill_request(ids, voice, required)
            after = (3 if len(text.split()) <= 4 else 1) + 2
            dstate = self._init(meta["mimi_state_manifest"])
            latents = self._latent_buffer
            pending, eos_step, first = 0, None, True

            def decode(count: int) -> np.ndarray:
                nonlocal dstate
                audio, *dstate = self._decoder.run(latents.decoder_input(count), dstate)
                return audio.numpy().reshape(-1)

            for step in range(max_gen):
                eos = self._decode_step(cache)
                if eos > meta["eos_threshold"] and eos_step is None and step >= meta["min_frames_before_eos"]:
                    eos_step = step
                if eos_step is not None and step >= eos_step + after:
                    self._trace(eos, sampled=False)
                    break
                noise = (rng.standard_normal((1, self.ldim)) * std).astype(np.float32)
                self._sample(noise)
                self._trace(eos, sampled=True)
                # Copy the latent before the next Flow replay overwrites it.
                slot = latents.slot(pending)
                self._stream.copy(slot.data_ptr(), self._sequence.data_ptr(), self.ldim * 4)
                pending += 1
                if first or pending >= latents.capacity:
                    audio = decode(pending)
                    pending = 0
                    if first:
                        n = min(meta["fade_in_samples"], len(audio))
                        audio[:n] *= np.linspace(0, 1, meta["fade_in_samples"], dtype=np.float32)[:n]
                        first = False
                    yield audio
            if pending:
                yield decode(pending)
        finally:
            # Synchronize before releasing decoder state or reusing the latent buffer.
            try:
                self._stream.synchronize()
            finally:
                self._active = False

    def close(self) -> None:
        self._check_thread()
        if self._closed:
            return
        if self._active:
            raise RuntimeError("Close the active synthesis generator before closing the engine")
        self._closed = True
        try:
            self._stream.synchronize()
            if self._profile_dir is not None:
                for attr in ("text_cond", "main", "flow", "dec"):
                    session = getattr(self, attr, None)
                    if session is not None:
                        self.profiles[attr] = Path(session.end_profiling())
        finally:
            # Drop the local session reference even if profiling failed.
            session = None
            # Sessions depend on their backing buffers and stream: release
            # bindings, sessions, buffers, then the stream.
            for cache in self._buckets.values():
                cache.binding = None
            for attr in ("_flow_binding", "_text", "_decoder", "text_cond", "main", "flow", "dec"):
                if hasattr(self, attr):
                    setattr(self, attr, None)
            self._buckets.clear()
            self.voices.clear()
            for attr in ("_sequence", "_empty_sequence", "_empty_text", "_conditioning", "_eos", "_position",
                         "_next_position", "_decode_offsets", "_noise", "_latent_buffer"):
                if hasattr(self, attr):
                    setattr(self, attr, None)
            self._stream.close()
