import os
import logging
import socketio
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import (
    DIM, LOG_LEVEL, CORS_ORIGINS, 
    SOCKETIO_PING_TIMEOUT, SOCKETIO_PING_INTERVAL,
    MAX_CLIENTS
)
from .labels import LABELS
from .utils import b64_to_bgr_image, preprocess_frame_bgr_exact
from .model_runtime import load_runtime_model, VideoInferenceService


# ------------------------------------------------------------------------------
# Logging Setup
# ------------------------------------------------------------------------------
logging.basicConfig(
    level=logging.getLevelName(LOG_LEVEL.upper()),
    format="[%(asctime)s] [PID:%(process)d] [%(levelname)s] %(message)s"
)
log = logging.getLogger("asl-socketio")

# ------------------------------------------------------------------------------
# FastAPI Base App (REST)
# ------------------------------------------------------------------------------
fastapi_app = FastAPI(title="ASL Realtime Backend (Socket.IO)", version="1.1.0")

fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS if CORS_ORIGINS != ["*"] else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_MODEL = None


@fastapi_app.on_event("startup")
def _startup():
    global _MODEL
    _MODEL = load_runtime_model()
    log.info(f"Model loaded: {_MODEL.__class__.__name__}")
    log.info(f"Allowed CORS origins: {CORS_ORIGINS}")


@fastapi_app.get("/healthz")
def health():
    log.debug("Health check endpoint hit")
    return {"status": "ok", "model": _MODEL.__class__.__name__}


@fastapi_app.get("/labels")
def get_labels():
    log.debug("Labels requested")
    return LABELS


# ------------------------------------------------------------------------------
# Socket.IO Server Configuration
# ------------------------------------------------------------------------------


# Socket.IO settings
sio = socketio.AsyncServer(
    async_mode="asgi",
    cors_allowed_origins=CORS_ORIGINS if CORS_ORIGINS != ["*"] else "*",
    ping_timeout=SOCKETIO_PING_TIMEOUT,
    ping_interval=SOCKETIO_PING_INTERVAL,
    max_http_buffer_size=10 * 1024 * 1024,  # 10MB max for base64 images
    # Reduce logging noise
    engineio_logger=False,
    logger=False,
)

# Combine FastAPI and Socket.IO
app = socketio.ASGIApp(sio, fastapi_app)
# app = socketio.ASGIApp(
#     sio,
#     fastapi_app,
#     socketio_path="socket.io"
# )
# Track one inference service per connected client
clients = {}


# ------------------------------------------------------------------------------
# Socket.IO Events
# ------------------------------------------------------------------------------

@sio.event
async def connect(sid, environ):
    # Turn new people away once the server is full
    if len(clients) >= MAX_CLIENTS:
        log.warning(f"[CONNECT] Max clients ({MAX_CLIENTS}) reached, rejecting {sid}")
        await sio.emit("error", {"message": "Server at capacity, please try again later"}, to=sid)
        await sio.disconnect(sid)
        return
    
    clients[sid] = VideoInferenceService(_MODEL)
    log.info(f"[CONNECT] Client {sid} connected from {environ.get('REMOTE_ADDR')} (Total: {len(clients)})")
    await sio.emit("status", {"message": "ready"}, to=sid)


@sio.event
async def disconnect(sid):
    if sid in clients:
        # Free this person's frames and model state
        try:
            clients[sid].cleanup()
        except Exception as e:
            log.error(f"[CLEANUP ERROR] Failed to cleanup client {sid}: {e}")
        
        del clients[sid]
        log.info(f"[DISCONNECT] Client {sid} disconnected and cleaned up")
    else:
        log.warning(f"[DISCONNECT] Unknown SID: {sid}")


@sio.event
async def frame(sid, data):
    """
    Client Event: 'frame'
    ---------------------
    Payload:
        { "image": "<base64 JPEG>" }

    Server emits:
        'prediction' → { "label": "<word>", "score": <float> }
    """
    svc = clients.get(sid)
    if svc is None:
        log.warning(f"[WARN] Received frame from unknown client {sid}")
        return

    try:
        img_bgr = b64_to_bgr_image(data["image"])
        frame_norm = preprocess_frame_bgr_exact(img_bgr, DIM)
        svc.add_frame_already_normalized(frame_norm)
    except Exception as e:
        log.error(f"[ERROR] Frame decode/preprocess failed for {sid}: {e}")
        return  # Skip frame silently to avoid client flood

    # Launch prediction thread (only when idle)
    launched = svc.maybe_launch_prediction()

    # Get current latest result
    result = svc.current_result()
    label, score = result["label"], result["score"]

    # Log new predictions and confident ones, not every frame
    if launched or (label != "none" and score > 0.6):
        log.info(f"[PREDICTION] Client {sid}: {label} ({score:.2f})")

    await sio.emit("prediction", {"label": label, "score": score}, to=sid)
