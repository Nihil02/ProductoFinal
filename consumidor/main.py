import os
import threading
import httpx2 as httpx
import time

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from contextlib import asynccontextmanager

from ram_buffer import RamBuffer
from buffer import Buffer
from rectificador import Rectificador

# URL consts
CACHE_URL = os.getenv("CACHE_URL", "").rstrip("/")
BUFFER_CAPACITY = int(os.getenv("BUFFER_CAPACITY", "32"))
BUFFER_SIZE = int(os.getenv("BUFFER_SIZE", "524288"))


def _worker_loop(
    buffer: Buffer,
    rectificador: Rectificador,
    http_client: httpx.Client,
):
    print("[Consumidor] Proceso iniciado.")
    while True:
        payload = buffer.dequeue()
        if payload is None:
            print("[Consumidor] Proceso terminado.")
            break

        try:
            key = payload["key"]
            plates = rectificador.rectify(payload["detections"])

            cache_body = {
                "key": key,
                "count": len(plates),
                "plates": plates,
            }

            if CACHE_URL:
                resp = http_client.put(f"{CACHE_URL}/internal/{key}", json=cache_body)
                if resp.status_code >= 400:
                    print(
                        f"[Consumidor] Cache respondió {resp.status_code} para {key}",
                        flush=True,
                    )
            else:
                print(
                    f"[Consumidor] Procesado key={key[:12]} placas={len(plates)}",
                    flush=True,
                )
        except Exception as e:
            print(f"[Consumidor] Error procesando payload {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rectificador = Rectificador()
    app.state.buffer = RamBuffer(capacity=BUFFER_CAPACITY, slot_size=BUFFER_SIZE)
    app.state.http = httpx.Client(timeout=10.0)

    app.state.worker = threading.Thread(
        target=_worker_loop,
        args=(app.state.buffer, app.state.rectificador, app.state.http),
        daemon=True,
    )
    app.state.worker.start()
    yield
    app.state.buffer.enqueue(None)
    app.state.worker.join(timeout=5.0)
    app.state.http.close()
    app.state.buffer.cleanup()


app = FastAPI(lifespan=lifespan)


@app.get("/health", status_code=200)
async def health():
    rectificador: Rectificador | None = getattr(app.state, "rectificador", None)
    buffer: Buffer | None = getattr(app.state, "buffer", None)

    if rectificador is None:
        raise HTTPException(
            status_code=503, detail="No se pudo inicializar el rectificador"
        )
    if buffer is None:
        raise HTTPException(status_code=503, detail="No se pudo inicializar el buffer")
    return {"status": "ok"}


@app.post("/enqueue", status_code=202)
def enqueue(payload: dict):
    if "key" not in payload or "detections" not in payload:
        raise HTTPException(status_code=400, detail="Faltan campos requeridos")

    ok = app.state.buffer.enqueue(payload)
    if not ok:
        raise HTTPException(status_code=503, detail="Buffer lleno")
    return {"status": "queued", "key": payload["key"]}
