import os
from pathlib import Path
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ============================================================
# 1. PATH
# ============================================================

DATASET_PATH = Path(os.getenv("CROP_DATASET_PATH", str(Path(__file__).resolve().parent.parent / "Crop_Project_Dataset")))


# ============================================================
# 2. IMAGE PREPROCESSING
# ============================================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),

    # Data augmentation for training images
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor(),

    # ImageNet normalization for pretrained models
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Validation and test images should NOT be randomly augmented
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# 3. LOAD DATASETS
# ============================================================

train_dataset = datasets.ImageFolder(
    DATASET_PATH / "train",
    transform=train_transform
)

validation_dataset = datasets.ImageFolder(
    DATASET_PATH / "validation",
    transform=val_test_transform
)

test_dataset = datasets.ImageFolder(
    DATASET_PATH / "test",
    transform=val_test_transform
)


# ============================================================
# 4. CREATE DATALOADERS
# ============================================================

BATCH_SIZE = 32

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


# ============================================================
# 5. INFORMATION
# ============================================================

class_names = train_dataset.classes
num_classes = len(class_names)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


print("=" * 60)
print("DATALOADER SETUP COMPLETE")
print("=" * 60)

print("Device:", device)
print("Number of classes:", num_classes)
print("Training images:", len(train_dataset))
print("Validation images:", len(validation_dataset))
print("Test images:", len(test_dataset))
print("Batch size:", BATCH_SIZE)
print("Training batches:", len(train_loader))
print("Validation batches:", len(validation_loader))
print("Test batches:", len(test_loader))

print("\nClasses:")
for i, name in enumerate(class_names):
    print(i, "->", name)

print("=" * 60)
