import torch
from torchvision import models


# ============================================================
# 1. DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. NUMBER OF CLASSES
# ============================================================

NUM_CLASSES = 16


# ============================================================
# 3. LOAD PRETRAINED RESNET-50
# ============================================================

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(weights=weights)


# ============================================================
# 4. REPLACE THE FINAL CLASSIFICATION LAYER
# ============================================================

input_features = model.fc.in_features

model.fc = torch.nn.Linear(
    input_features,
    NUM_CLASSES
)


# ============================================================
# 5. MOVE MODEL TO GPU
# ============================================================

model = model.to(device)


# ============================================================
# 6. PRINT MODEL INFORMATION
# ============================================================

print("=" * 60)
print("MODEL SETUP COMPLETE")
print("=" * 60)

print("Model: ResNet-50")
print("Transfer Learning: Yes")
print("Number of classes:", NUM_CLASSES)
print("Device:", device)

print("\nFinal classification layer:")
print(model.fc)

print("=" * 60)