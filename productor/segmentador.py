import base64
from pathlib import Path
import threading

import cv2
import numpy as np
import onnxruntime as ort
import time
import os

# PATH consts
PARENT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(
    os.getenv("MODEL_PATH", Path(__file__).resolve().parent / "modelo" / "best.onnx")
)
# Model parameters
IMGSZ = 640
CONF_THRES = 0.25
IOU_THRES = 0.7


class Segmentador:
    def __init__(self):
        # Precargar librerías dinámicas de CUDA/cuDNN instaladas vía pip (si aplica)
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()

        # Escoger proveedores disponibles (De preferencia GPU, sino CPU)
        preferred = [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
        available = ort.get_available_providers()
        providers = [p for p in preferred if p in available] or ["CPUExecutionProvider"]

        self.onnx_model = ort.InferenceSession(str(MODEL_PATH), providers=providers)
        self.input_name = self.onnx_model.get_inputs()[0].name
        self.providers = self.onnx_model.get_providers()
        self._run_lock = threading.Lock()

        # Calentamiento del modelo
        dummy = np.zeros((1, 3, IMGSZ, IMGSZ), dtype=np.float32)
        self.onnx_model.run(None, {self.input_name: dummy})

        print(f"[Productor] Modelo ONNX cargado desde {MODEL_PATH}")
        print(f"[Productor] ORT con {self.providers}")

    def segment(self, img_ori):
        img_w, img_h = img_ori.shape[1], img_ori.shape[0]

        # 2) Preprocesamiento de la imagen limitando los tamaños a 640 x 640 (letterbox y normalización a [0, 1])
        r = min(IMGSZ / img_h, IMGSZ / img_w)
        new_w, new_h = int(round(img_w * r)), int(round(img_h * r))
        pad_w, pad_h = (IMGSZ - new_w) / 2, (IMGSZ - new_h) / 2
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))

        img = cv2.copyMakeBorder(
            cv2.resize(img_ori, (new_w, new_h)),
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        blob = img.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]

        # cv2.imwrite(str(PARENT_DIR / "output" / img_path.name), img)

        # 3) Extracción de características multiescala mediante el backbone CNN (bloques C3k2 y SPPF)
        # 4) Fusión multiescala semántica y espacial mediante el neck FPN-PAN
        # 5) Predicción de cajas delimitadoras, confianza y máscaras.
        with self._run_lock:
            preds, protos = self.onnx_model.run(None, {self.input_name: blob})
        preds, protos = preds[0].T, protos[0]  # pyright: ignore[reportIndexIssue]

        # 6) Postprocesamiento, descarte de predicciones con confianza menor a 0.25 y de cajas con IoU mayor a 0.7
        scores = preds[:, 4]
        keep = scores >= CONF_THRES
        preds, scores = preds[keep], scores[keep]
        detections = []
        if len(preds) > 0:
            boxes_xywh = np.column_stack(
                [
                    preds[:, 0] - preds[:, 2] / 2,
                    preds[:, 1] - preds[:, 3] / 2,
                    preds[:, 2],
                    preds[:, 3],
                ]
            ).tolist()
            indices = np.asarray(
                cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), CONF_THRES, IOU_THRES)
            ).flatten()

            if len(indices) > 0:
                coefs = preds[indices, 5:]
                logits = np.clip(np.matmul(coefs, protos.reshape(32, -1)), -50.0, 50.0)
                masks_160 = (1.0 / (1.0 + np.exp(-logits))).reshape(-1, 160, 160)

                for idx, mask_160 in zip(indices, masks_160):
                    bx1 = int(
                        np.clip(
                            (preds[idx, 0] - preds[idx, 2] / 2 - left) / r, 0, img_w
                        )
                    )
                    by1 = int(
                        np.clip((preds[idx, 1] - preds[idx, 3] / 2 - top) / r, 0, img_h)
                    )
                    bx2 = int(
                        np.clip(
                            (preds[idx, 0] + preds[idx, 2] / 2 - left) / r, 0, img_w
                        )
                    )
                    by2 = int(
                        np.clip((preds[idx, 1] + preds[idx, 3] / 2 - top) / r, 0, img_h)
                    )
                    if bx2 <= bx1 or by2 <= by1:
                        continue

                    mask_640 = cv2.resize(mask_160, (IMGSZ, IMGSZ))
                    mask_orig = cv2.resize(
                        mask_640[top : IMGSZ - bottom, left : IMGSZ - right],
                        (img_w, img_h),
                    )

                    mask_crop = (mask_orig[by1:by2, bx1:bx2] > 0.5).astype(
                        np.uint8
                    ) * 255
                    roi = img_ori[by1:by2, bx1:bx2]

                    ok_mask, mask_png = cv2.imencode(".png", mask_crop)
                    ok_roi, roi_png = cv2.imencode(".png", roi)
                    if not ok_mask or not ok_roi:
                        continue

                    detections.append(
                        {
                            "conf": float(scores[idx]),
                            "bbox": [bx1, by1, bx2, by2],
                            "mask_png_b64": base64.b64encode(mask_png.tobytes()).decode(
                                "ascii"
                            ),
                            "roi_png_b64": base64.b64encode(roi_png.tobytes()).decode(
                                "ascii"
                            ),
                        }
                    )

        return detections


if __name__ == "__main__":
    start_time = time.perf_counter()
    print("[Productor] Proceso iniciado.")
    img_dir = PARENT_DIR / "modelo" / "UC3M-LP" / "images" / "val"

    productor = Segmentador()

    # 1) Selección de imágenes de entrada
    img_formats = {".jpg", ".jpeg", ".png"}
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in img_formats)
    if not images:
        print(f"[Productor] No se encontraron imagenes en {img_dir}")
    else:
        detections_total = 0

        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            detections = productor.segment(img)
            detections_total += len(detections)

        print(
            f"[Productor] Proceso finalizado ({len(images)} imágenes y {detections_total} placas detectadas en {time.perf_counter() - start_time:.4f} s)."
        )
