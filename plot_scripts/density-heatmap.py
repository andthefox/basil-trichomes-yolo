import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import yaml 


labels_dir = 'results/labels/var2/down'  # change this path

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

if not centers_x:
    print("Нет аннотаций с объектами.")
else:
    print(f"Обработано {len(centers_x)} объектов.")

heatmap, xedges, yedges = np.histogram2d(
    centers_x, centers_y, bins=35, range=[[0, 1], [0, 1]]
)

plt.figure(figsize=(8, 6))
sns.heatmap(heatmap.T, cmap='viridis', square=True)
plt.xlabel('Нормализованная координата X (0 - слева, 1 - справа)')
plt.ylabel('Нормализованная координата Y (0 - сверху, 1 - снизу)')
plt.title('Тепловая карта расположения центров объектов')
plt.show()
