from ultralytics import YOLO
import torch
import multiprocessing

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    multiprocessing.freeze_support()
    model_path = './basil-11l-v5/weights/best.pt'

    model = YOLO(model_path).to(device)

    results = model.train(
        data="basilv5/data.yaml",
        epochs=80,
        imgsz=(256, 256),
        batch=64,
    )

    results = model.val()
