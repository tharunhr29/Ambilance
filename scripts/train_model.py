from ultralytics import YOLO

model = YOLO("models/yolov8n.pt")

model.train(
    data="dataset/data.yaml",
    epochs=10,
    imgsz=320,
    batch=4
)