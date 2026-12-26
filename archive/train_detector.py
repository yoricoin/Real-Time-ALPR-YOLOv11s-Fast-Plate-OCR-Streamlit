from ultralytics import YOLO

def train_model():
    # Load a pre-trained YOLOv11n model
    model = YOLO("yolo11n.pt")

    # Train the model
    # Use data.yaml for configuration
    # epochs=50 is a good start for a large dataset
    # imgsz=416 matches the dataset's Roboflow images
    results = model.train(
        data="data.yaml",
        epochs=50,
        imgsz=240,
        batch=16,
        device=0,  # RTX 4060
        name="license_plate_detector"
    )

if __name__ == "__main__":
    train_model()
