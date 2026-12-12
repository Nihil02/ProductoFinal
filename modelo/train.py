from ultralytics import YOLO
from pathlib import Path

PARENT_DIR = Path(__file__).resolve().parent

if __name__ == "__main__":
    model = YOLO(str(PARENT_DIR / "yolo11n-seg.pt"))
    model.train(
        data=str(PARENT_DIR / "UC3M-LP" / "UC3M-LP-lp.yaml"),
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        project=str(PARENT_DIR / "runs"),
        name="uc3m_seg",
    )
