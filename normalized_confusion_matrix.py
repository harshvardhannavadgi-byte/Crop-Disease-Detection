
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from data_loader import test_loader, class_names
from model import model as base_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    "results/best_finetuned_model.pth",
    map_location=device,
    weights_only=True
)

model = base_model
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

all_predictions = []
all_labels = []

print("Generating normalized confusion matrix...")

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

# Convert each actual class row into percentages
row_totals = cm.sum(axis=1, keepdims=True)
cm_normalized = cm / row_totals * 100

fig, ax = plt.subplots(figsize=(15, 13))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm_normalized,
    display_labels=class_names
)

display.plot(
    ax=ax,
    xticks_rotation=90,
    cmap="Blues",
    values_format=".1f",
    colorbar=True
)

plt.title("Normalized Confusion Matrix - Fine-Tuned ResNet-50")
plt.tight_layout()

output_path = "results/normalized_confusion_matrix.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")

print("Saved normalized confusion matrix to:", output_path)

plt.show()
