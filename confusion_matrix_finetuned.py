
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from data_loader import test_loader, class_names
from model import model as base_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the fine-tuned model checkpoint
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

print("Generating confusion matrix...")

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

fig, ax = plt.subplots(figsize=(15, 13))
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    xticks_rotation=90,
    cmap="Blues",
    colorbar=False
)

plt.title("Fine-Tuned ResNet-50 Confusion Matrix")
plt.tight_layout()

# Save the figure for your report and PPT
output_path = "results/fine_tuned_confusion_matrix.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
print("Saved confusion matrix to:", output_path)

plt.show()


