from ultralytics import YOLO

import torch

import csv
from tqdm import tqdm

from PIL import Image

import dotenv, pathlib
dotenv.load_dotenv()

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model_path = './models/basil-11l-v5/weights/best.pt'

image_path = './images/QSh-normalized/'
images_vars = (
    (1, 'up'),
    (1, "down"),
    (2, 'up'),
    (2, 'down'),
    (3, 'up'),
    (3, 'down'),
    (4, 'up'),
    (4, 'down'),
)
results_dir = './results/'

print(torch.version.cuda)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

model = YOLO(model_path).to(device)
print(model.info())
# metrics = model.val()
detection_model = AutoDetectionModel.from_pretrained(
    model_type='ultralytics',
    model_path=model_path,
    confidence_threshold=0.5,
    device=device,
)


def run_images(var, side):
    leg = 'var'+str(var)+'/'+side+'/'
    images_path = pathlib.Path(image_path+leg)
    images = list(images_path.iterdir())

    result_path = pathlib.Path(f'{results_dir}/results/data.csv')
    result_path.parent.mkdir(parents=True, exist_ok=True)

    for _image in tqdm(images):
        image = Image.open(_image)
        result = get_sliced_prediction(
            image,
            detection_model,
            slice_height=220,
            slice_width=220,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            verbose=False,
        )

        with open(result_path, 'a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow((var, side, len(result.object_prediction_list)))

        result.export_visuals(
            export_dir=f'{results_dir}/visuals/{leg}',
            file_name=f'{_image.stem}',
            text_size=0.3,
            rect_th=1
        )

        label_path = pathlib.Path(f'{results_dir}/labels/{leg}{_image.stem}.txt')
        label_path.parent.mkdir(parents=True, exist_ok=True)
        with open(label_path, 'w') as f:
            for prediction in result.object_prediction_list:
                bbox = prediction.bbox
                center_x = (bbox.minx + bbox.maxx) / 2
                center_y = (bbox.miny + bbox.maxy) / 2
                width = bbox.maxx - bbox.minx
                height = bbox.maxy - bbox.miny
                label = (
                    f"{prediction.category.id} {center_x / image.width} " +
                    f"{center_y / image.height} {width / image.width} " +
                    f"{height / image.height}\n"
                )
                f.write(label)


x = 1
for var in images_vars:
    run_images(var[0], var[1])
    print(f'{x} of {len(images_vars)} ready')
    x += 1
