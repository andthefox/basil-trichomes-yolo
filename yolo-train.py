from ultralytics import YOLO

import torch
import pandas as pd
import dotenv
import multiprocessing

dotenv.load_dotenv()

if __name__ == '__main__':
    multiprocessing.freeze_support()
    print(str(torch.version.cuda))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(str(device))

    model = YOLO('yolo11l.pt').to(device)
    print(str(model.info()))

    results = model.train(
        name='basil-11x',
        project='models',
        data='data.yaml',
        imgsz=256,
        epochs=60,
        seed=42,
    )

    model_path = './models/basil-11l-v5/weights/best.pt'
    model = YOLO(model_path).to(device)
    print(str(model.info()))

    metrics = model.val()
    pd.DataFrame(metrics.results_dict.items(), columns=['metrics', 'value'])
