import torch
from torchvision import models

from data_loader import train_loader


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Load pretrained ResNet-50
weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)

# Change output layer to 16 classes
model.fc = torch.nn.Linear(
    model.fc.in_features,
    16
)

# Move model to GPU
model = model.to(device)

# Evaluation mode
model.eval()


# Get one batch
images, labels = next(iter(train_loader))

print("=" * 60)
print("SINGLE BATCH TEST")
print("=" * 60)

print("Image batch shape:", images.shape)
print("Label batch shape:", labels.shape)
print("Device before GPU:", images.device)


# Move batch to GPU
images = images.to(device)
labels = labels.to(device)

print("Images moved to:", images.device)


# Forward pass
with torch.no_grad():
    outputs = model(images)


print("Model output shape:", outputs.shape)
print("Model output device:", outputs.device)

print("=" * 60)
print("BATCH TEST SUCCESSFUL")
print("=" * 60)