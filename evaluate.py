import torch
from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import numpy as np

from data_loader import (
    test_loader,
    class_names,
    num_classes,
    device
)


# ============================================================
# 1. LOAD MODEL
# ============================================================

checkpoint = torch.load(
    "results/best_finetuned_model.pth",
    map_location=device,
    weights_only=False
)

model = models.resnet50(weights=None)

model.fc = torch.nn.Linear(
    model.fc.in_features,
    num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()


# ============================================================
# 2. TEST MODEL
# ============================================================

all_predictions = []
all_labels = []

print("=" * 60)
print("TESTING MODEL")
print("=" * 60)

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


# ============================================================
# 3. ACCURACY
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\nTest Accuracy:")
print(f"{accuracy * 100:.2f}%")


# ============================================================
# 4. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    all_labels,
    all_predictions,
    target_names=class_names,
    digits=4,
    zero_division=0
)

print(report)


# ============================================================
# 5. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)


# ============================================================
# 6. SUMMARY
# ============================================================

print("=" * 60)
print("EVALUATION COMPLETE")
print("=" * 60)

print(
    f"Test Accuracy: {accuracy * 100:.2f}%"
)

print(
    "Test images evaluated:",
    len(all_labels)
)

print(
    "Number of classes:",
    num_classes
)

print("=" * 60)