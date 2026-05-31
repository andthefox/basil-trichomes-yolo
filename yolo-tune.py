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

    model_path = './models/basil-11l-v5/weights/best.pt'

    model = YOLO(model_path).to(device)
    print(str(model.info()))

    metrics = model.val()
    print(pd.DataFrame(metrics.results_dict.items(), columns=['metrics', 'value']))

    model.tune(
        data='data.yaml', project='basil-11-l-v5-tune',
        epochs=60, iterations=100,  # batch=12,
        optimizer='AdamW', imgsz=[256, 256],
        save=False,
    )
