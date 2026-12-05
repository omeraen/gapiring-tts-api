from __future__ import annotations

import asyncio
import secrets
from collections.abc import Callable, Generator, Mapping
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from gapiring import SAMPLE_RATE, VOICES
from gapiring.engine import EVENTS, HESITANT_MANNERS, ROLE_MANNERS, SERIOUS_GENRES
from gapiring.text_front import REGISTERS
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Send

from .config import MAX_FRAGMENT_CHARS, MODEL_ID, MODEL_REVISION, Settings
from .schemas import SpeechRequest
from .synthesis import Synthesizer

bearer = HTTPBearer(auto_error=False, scheme_name="TTS API key")


async def require_api_key(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None,
) -> None:
    settings: Settings = request.app.state.settings
    if credentials is None or not secrets.compare_digest(
        credentials.credentials.encode("utf-8"), settings.api_key.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid TTS API key",
            headers={"WWW-Authenticate": "Bearer"},
        )


class AuthenticatedRoute(APIRoute):
    """Check the key even before FastAPI parses a potentially invalid JSON body."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def authenticated_handler(request: Request) -> Response:
            await require_api_key(request, await bearer(request))
            return await handler(request)

        return authenticated_handler


def get_synthesizer(request: Request) -> Synthesizer:
    synthesizer = getattr(request.app.state, "synthesizer", None)
    if synthesizer is None:
        raise HTTPException(status_code=503, detail="Model is not ready")
    return synthesizer


class PCMStreamingResponse(StreamingResponse):
    """Serialize access to the one model, and clean up on disconnect."""

    def __init__(self, chunks: Generator[bytes, None, None], lock: asyncio.Lock) -> None:
        self._chunks = chunks
        self._lock = lock
        super().__init__(chunks, media_type="audio/pcm", headers={"Cache-Control": "no-store"})

    async def stream_response(self, send: Send) -> None:
        # Waiting for the model doesn't occupy a threadpool worker. Starlette
        # advances the synchronous generator in its threadpool, not on the
        # event loop. The lock is held through the last chunk or disconnect.
        async with self._lock:
            try:
                await super().stream_response(send)
            finally:
                self._chunks.close()


def error_response(
    status: int,
    message: str,
    param: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    kind = (
        "authentication_error"
        if status == 401
        else "server_error" if status >= 500 else "invalid_request_error"
    )
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": kind, "param": param, "code": None}},
        headers=headers,
    )


def create_app(
    settings: Settings | None = None,
    *,
    load_synthesizer: Callable[[], Synthesizer] = Synthesizer.load,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Fail fast if the local API key is missing, before downloading weights.
        app.state.settings = settings if settings is not None else Settings.from_env()
        app.state.synthesizer = None
        app.state.synthesis_lock = asyncio.Lock()
        app.state.synthesizer = await run_in_threadpool(load_synthesizer)
        try:
            yield
        finally:
            app.state.synthesizer = None

    app = FastAPI(
        title="Gapi TTS",
        description="Local Uzbek text-to-speech with the original Gapiring Large v2 FP32 model.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        error = exc.errors()[0]
        param = ".".join(str(part) for part in error["loc"] if part != "body") or None
        message = f"{param}: {error['msg']}" if param else error["msg"]
        return error_response(400, message, param)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return error_response(exc.status_code, str(exc.detail), headers=exc.headers)

    # Security(bearer) publishes the Bearer scheme in OpenAPI. AuthenticatedRoute
    # performs the actual authentication before any body parsing or validation.
    router = APIRouter(route_class=AuthenticatedRoute, dependencies=[Security(bearer)])

    @router.get("/health", responses={401: {"description": "Unauthorized"}, 503: {"description": "Model not ready"}})
    async def health(request: Request) -> dict:
        get_synthesizer(request)
        return {"status": "ok", "ready": True, "model": MODEL_ID, "precision": "fp32", "revision": MODEL_REVISION}

    @router.get("/v1/voices", responses={401: {"description": "Unauthorized"}})
    async def voices(request: Request) -> dict:
        synthesizer = get_synthesizer(request)
        settings: Settings = request.app.state.settings
        return {
            "model": MODEL_ID,
            "voices": [{"id": voice, "gender": "female" if voice == "f1" else "male"} for voice in VOICES],
            "roles": ROLE_MANNERS,
            "modifiers": {
                "serious": {"narrator": SERIOUS_GENRES},
                "hesitant": {"assistant": HESITANT_MANNERS},
                "mutually_exclusive": ["serious", "hesitant"],
            },
            "sound_tags": list(EVENTS),
            "normalization": [*REGISTERS, None],
            "response_formats": ["pcm", "wav"],
            "audio": {"sample_rate": SAMPLE_RATE, "channels": 1, "encoding": "pcm_s16le"},
            "limits": {
                "max_input_chars": settings.max_input_chars,
                "max_fragment_chars": MAX_FRAGMENT_CHARS,
                "pause": {"minimum": 0, "maximum": 10, "unit": "seconds"},
                "seed": {"minimum": 0, "default": 0},
                "temperature": {"minimum": 0, "default": synthesizer.default_temperature},
            },
        }

    @router.post(
        "/v1/audio/speech",
        response_class=Response,
        responses={
            200: {
                "description": "24 kHz mono PCM16 LE stream or complete WAV file",
                "content": {
                    "audio/pcm": {"schema": {"type": "string", "format": "binary"}},
                    "audio/wav": {"schema": {"type": "string", "format": "binary"}},
                },
            },
            400: {"description": "Invalid request"},
            401: {"description": "Unauthorized"},
            503: {"description": "Model not ready"},
            "default": {"description": "Other HTTP or synthesis errors"},
        },
    )
    async def speech(payload: SpeechRequest, request: Request) -> Response:
        synthesizer = get_synthesizer(request)
        settings: Settings = request.app.state.settings
        try:
            plan = await run_in_threadpool(synthesizer.prepare, payload, settings.max_input_chars)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        lock: asyncio.Lock = request.app.state.synthesis_lock
        if payload.response_format == "pcm":
            return PCMStreamingResponse(synthesizer.stream_pcm(plan), lock)
        # WAV needs its final data length in the header. Finish it before
        # returning the response, using the same PCM synthesis path.
        async with lock:
            try:
                audio = await run_in_threadpool(synthesizer.wav, plan)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    app.include_router(router)
    return app


app = create_app()
