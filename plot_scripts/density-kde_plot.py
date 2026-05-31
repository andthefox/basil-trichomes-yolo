import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
import yaml


labels_dir = 'results/labels/var5/up'  # path to change

yaml_path = 'data.yaml'

with open(yaml_path, 'r') as f:
    data_yaml = yaml.safe_load(f)
class_names = data_yaml.get('names', [])

centers_x = []
centers_y = []

for root, dirs, files in os.walk(labels_dir):
    for filename in files:
        if filename.endswith('.txt'):
            file_path = os.path.join(root, filename)
            with open(file_path, 'r') as f:
                for line in f:
                    if line.strip():
                        parts = line.split()
                        class_id = int(parts[0])
                        x = float(parts[1])
                        y = float(parts[2])
                        centers_x.append(x)
                        centers_y.append(y)

# Визуализация
sns.kdeplot(x=centers_x, y=centers_y, fill=True, cmap='Greens', thresh=0, levels=10)
plt.title('Оценка плотности распределения трихомов')
plt.xlabel('Ширина листа')
plt.ylabel('Длина листа')
plt.show()
