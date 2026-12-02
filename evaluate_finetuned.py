
import torch
from sklearn.metrics import accuracy_score, classification_report

# Import the objects already created by data_loader.py
from data_loader import test_loader, class_names
from model import model as base_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load the model architecture
model = base_model

# Load fine-tuned weights
checkpoint = torch.load(
    "results/best_finetuned_model.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

all_predictions = []
all_labels = []

print("Evaluating fine-tuned model on test images...")

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())

accuracy = accuracy_score(all_labels, all_predictions)

print("\n===== FINE-TUNED MODEL RESULTS =====")
print(f"Test images: {len(all_labels)}")
print(f"Test accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )
)
