from pathlib import Path

from ultralytics import YOLO

PARENT_DIR = Path(__file__).resolve().parent

# Load trained YOLO11n-seg model
model = YOLO(str(PARENT_DIR / "weights" / "best.pt"))

# Export the model to ONNX format (FP32)
model.export(format="onnx", imgsz=640, simplify=True, dynamic=False)
