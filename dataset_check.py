import os
from pathlib import Path
from torchvision import datasets

DATASET_PATH = Path(os.getenv("CROP_DATASET_PATH", str(Path(__file__).resolve().parent.parent / "Crop_Project_Dataset")))

train_dataset = datasets.ImageFolder(
    DATASET_PATH / "train"
)

validation_dataset = datasets.ImageFolder(
    DATASET_PATH / "validation"
)

test_dataset = datasets.ImageFolder(
    DATASET_PATH / "test"
)

print("=" * 50)
print("DATASET CHECK")
print("=" * 50)

print("Training images:", len(train_dataset))
print("Validation images:", len(validation_dataset))
print("Test images:", len(test_dataset))

print("Number of classes:", len(train_dataset.classes))

print("\nClasses:")
for i, class_name in enumerate(train_dataset.classes):
    print(i, "->", class_name)

print("\nClass mapping identical:")
print(
    train_dataset.class_to_idx == validation_dataset.class_to_idx
    and train_dataset.class_to_idx == test_dataset.class_to_idx
)

print("=" * 50)
