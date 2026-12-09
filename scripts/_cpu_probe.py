"""Load pinned, unmodified ONNX graphs for numerical checks in an isolated CPU process.

This module is only used by validation subprocesses, not the service. It
does not define or provide an alternate synthesis backend.
"""
from __future__ import annotations

import os
from pathlib import Path

from gapiring.engine import PocketONNX

from gapi_tts.onnx_graph import _verify_source


def load_original(bundle: Path) -> PocketONNX:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("The CPU numerical probe requires a dedicated process without CUDA visibility")
    _verify_source(bundle)
    # Prevent the upstream loader's suffix search from accepting quantized
    # files. Every requested graph must be the original FP32 export.
    for name in ("text_conditioner", "flow_lm_main", "flow_lm_flow", "mimi_decoder"):
        if not (bundle / f"{name}.onnx").is_file():
            raise FileNotFoundError(bundle / f"{name}.onnx")
    model = PocketONNX(bundle)
    for session in (model.text_cond, model.main, model.flow, model.dec):
        assert session.get_providers() == ["CPUExecutionProvider"]
    return model
