from pathlib import Path
import random

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from collections import defaultdict
from sklearn.metrics import confusion_matrix
import seaborn as sns

NUM_CLASSES = 5
NUM_SAMPLES = 35

data_folder = Path('C:/Users/fontaineha/OneDrive - AGR-AGR/Documents/data/WeedPhenologicalDatasetV3/BBCH2')

class_folders = [folder for folder in data_folder.iterdir() if folder.is_dir()]
classes = [folder.name for folder in class_folders]

sampled_images = []
for class_folder in class_folders:
    image_files = list(class_folder.glob('*'))
    random.shuffle(image_files)
    sampled_images.extend(image_files[:NUM_SAMPLES])

random.shuffle(sampled_images)

correct_predictions = 0
confusion_matrix_counts = defaultdict(int)

for image_path in sampled_images:
    print(f"Enter the predicted class: ")
    for i, elem in enumerate(classes):
        print(f"{i + 1} - {elem.upper()}")
    image = cv2.imread(image_path.__str__())
    cv2.imshow("image", cv2.resize(image, (256, 256)))
    while True:
        k = cv2.waitKey(0)
        if k == ord("1"):
            predicted_class = 0
            break
        elif k == ord("2"):
            predicted_class = 1
            break
        elif k == ord("3"):
            predicted_class = 2
            break
        elif k == ord("4"):
            predicted_class = 3
            break
        elif k == ord("5"):
            predicted_class = 4
            break
    cv2.destroyAllWindows()

    actual_class = classes.index(image_path.parent.name)

    print(f"Predicted: {classes[predicted_class]}\nActual: {classes[actual_class]}\n==================")
    if predicted_class == actual_class:
        correct_predictions += 1

    confusion_matrix_counts[(actual_class, predicted_class)] += 1

accuracy = (correct_predictions / len(sampled_images)) * 100

print(f"Accuracy: {accuracy}%")

unique_classes = np.unique([key[0] for key in confusion_matrix_counts.keys()])

num_classes = len(unique_classes)
confusion_matrix_array = np.zeros((num_classes, num_classes), dtype=np.int32)

for (actual, predicted), count in confusion_matrix_counts.items():
    confusion_matrix_array[actual, predicted] = count

print("Confusion Matrix:")
print(confusion_matrix_array)

plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix_array, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.savefig("./outputs/confusion_matrix.png")
plt.show()
