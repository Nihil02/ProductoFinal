import hashlib
import os
import time
import cv2
import numpy as np
import httpx2 as httpx

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from contextlib import asynccontextmanager

from segmentador import Segmentador

# URL consts
CACHE_URL = os.getenv("CACHE_URL", "").rstrip("/")
BUFFER_URL = os.getenv("BUFFER_URL", "").rstrip("/")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.segmentador = Segmentador()
    app.state.http = httpx.Client(timeout=10.0)
    yield
    app.state.http.close()


app = FastAPI(lifespan=lifespan)


def _process_image(
    img_bytes: bytes,
    segmentador: Segmentador,
    http_client: httpx.Client,
):
    req_start_ns = time.time_ns()
    img_key = hashlib.sha256(img_bytes).hexdigest()

    if CACHE_URL:
        try:
            cache_resp = http_client.head(f"{CACHE_URL}/internal/{img_key}")
            if cache_resp.status_code == 200:
                return 200, {"key": img_key, "status": "cached"}
        except httpx.HTTPError:
            raise HTTPException(status_code=502, detail=f"Error consultando cache")

    img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="No se pudo decodificar la imagen")

    detections = segmentador.segment(img)
    payload = {
        "key": img_key,
        "req_start_ns": req_start_ns,
        "detections": detections,
    }

    if BUFFER_URL:
        try:
            buf_resp = http_client.post(f"{BUFFER_URL}/enqueue", json=payload)
        except httpx.HTTPError:
            raise HTTPException(status_code=502, detail=f"Error enviando al buffer")

        if buf_resp.status_code == 503:
            raise HTTPException(status_code=503, detail="Buffer lleno")
        if buf_resp.status_code >= 400:
            raise HTTPException(
                status_code=502,
                detail=f"Buffer respondió {buf_resp.status_code}",
            )
        return 202, {
            "key": img_key,
            "status": "queued",
            "detections_count": len(detections),
        }

    return 200, payload


@app.get("/health", status_code=200)
async def health():
    segmentador: Segmentador | None = getattr(app.state, "segmentador", None)
    if segmentador is None:
        raise HTTPException(
            status_code=503, detail="No se pudo inicializar el segmentador"
        )
    return {"status": "ok", "providers": segmentador.providers}


@app.post("/segment")
def segment(response: Response, file: UploadFile = File(...)):
    img_bytes = file.file.read()
    status_code, body = _process_image(img_bytes, app.state.segmentador, app.state.http)
    response.status_code = status_code
    return body


# Pasar varias imagenes para segmentar
@app.post("/segment_batch")
async def segment_batch():
    return {"": ""}
