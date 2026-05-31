import os
import yaml  # Для чтения YAML, если нужно имена классов

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Путь к папке с аннотациями (train + val)
labels_dir = 'results-qs-07-11-25/labels/var5/up'  # Замените на ваш путь

# Путь к YAML для имён классов (опционально)
yaml_path = 'data.yaml'  # Замените на ваш

# Чтение имён классов из YAML
with open(yaml_path, 'r') as f:
    data_yaml = yaml.safe_load(f)
class_names = data_yaml.get('names', [])  # Если нет, используем номера классов

centers_x = []
centers_y = []

for root, dirs, files in os.walk(labels_dir):
    for filename in files:
        if filename.endswith('.txt'):
            file_path = os.path.join(root, filename)
            with open(file_path, 'r') as f:
                for line in f:
                    if line.strip():  # Игнорируем пустые строки
                        parts = line.split()
                        class_id = int(parts[0])  # Можно добавить фильтр: if class_id == 0:
                        x = float(parts[1])  # Центр по X (нормализованный, 0-1)
                        y = float(parts[2])  # Центр по Y (нормализованный, 0-1)
                        centers_x.append(x)
                        centers_y.append(y)

# Визуализация
sns.scatterplot(x=centers_x, y=centers_y, alpha=0.5, size=5, color='green')  # Зеленый для имитации листа
plt.title('Распределение трихомов на поверхности листа')
plt.xlabel('Ширина листа')
plt.ylabel('Длина листа')
plt.show()
