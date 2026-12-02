import os
from pathlib import Path
from torchvision import datasets
from collections import Counter


DATASET_PATH = Path(os.getenv("CROP_DATASET_PATH", str(Path(__file__).resolve().parent.parent / "Crop_Project_Dataset")))


# Load the training dataset
train_dataset = datasets.ImageFolder(
    DATASET_PATH / "train"
)


# Count images in each class
class_counts = Counter(
    train_dataset.targets
)


print("=" * 60)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 60)

for class_index, class_name in enumerate(train_dataset.classes):
    count = class_counts[class_index]
    print(f"{class_name:<35} : {count}")


print("=" * 60)

print("Largest class:",
      max(class_counts.values()))

print("Smallest class:",
      min(class_counts.values()))

print("Imbalance ratio:",
      round(
          max(class_counts.values()) /
          min(class_counts.values()),
          2
      ))

print("=" * 60)
