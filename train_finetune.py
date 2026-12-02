import os
import torch
from torchvision import models
from torch import nn, optim

from data_loader import (
    train_loader,
    validation_loader,
    train_dataset,
    class_names,
    num_classes,
    device
)


# ============================================================
# 1. SETTINGS
# ============================================================

NUM_EPOCHS = 5
LEARNING_RATE = 0.0001

os.makedirs("results", exist_ok=True)


# ============================================================
# 2. CLASS WEIGHTS
# ============================================================

class_counts = torch.bincount(
    torch.tensor(train_dataset.targets)
)

total_samples = len(train_dataset)

class_weights = total_samples / (
    num_classes * class_counts.float()
)

class_weights = class_weights.to(device)


# ============================================================
# 3. LOAD PRETRAINED RESNET-50
# ============================================================

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(weights=weights)


# ============================================================
# 4. FREEZE EVERYTHING FIRST
# ============================================================

for parameter in model.parameters():
    parameter.requires_grad = False


# ============================================================
# 5. UNFREEZE LAYER4
# ============================================================

for parameter in model.layer4.parameters():
    parameter.requires_grad = True


# ============================================================
# 6. REPLACE FINAL CLASSIFIER
# ============================================================

input_features = model.fc.in_features

model.fc = nn.Linear(
    input_features,
    num_classes
)


# ============================================================
# 7. MOVE TO GPU
# ============================================================

model = model.to(device)


# ============================================================
# 8. LOSS
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)


# ============================================================
# 9. OPTIMIZER
# ============================================================

optimizer = optim.Adam(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=LEARNING_RATE
)


# ============================================================
# 10. TRAINING
# ============================================================

best_validation_accuracy = 0.0


print("=" * 60)
print("STARTING FINE-TUNING")
print("=" * 60)

print("Device:", device)
print("Model: ResNet-50")
print("Transfer Learning: Yes")
print("Layer4 trainable: Yes")
print("Earlier layers frozen: Yes")
print("Epochs:", NUM_EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("=" * 60)


for epoch in range(NUM_EPOCHS):

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() *
            images.size(0)
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        total += labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()


    train_loss = running_loss / total

    train_accuracy = (
        100 * correct / total
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    validation_loss = 0.0
    validation_correct = 0
    validation_total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            validation_loss += (
                loss.item() *
                images.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            validation_total += labels.size(0)

            validation_correct += (
                predictions == labels
            ).sum().item()


    validation_loss /= validation_total

    validation_accuracy = (
        100 *
        validation_correct /
        validation_total
    )


    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print(
        f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]"
    )

    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Accuracy: {train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss: {validation_loss:.4f}"
    )

    print(
        f"Validation Accuracy: "
        f"{validation_accuracy:.2f}%"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if validation_accuracy > best_validation_accuracy:

        best_validation_accuracy = (
            validation_accuracy
        )

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),
                "class_names":
                    class_names,
                "num_classes":
                    num_classes,
                "validation_accuracy":
                    validation_accuracy
            },
            "results/best_finetuned_model.pth"
        )

        print("✓ Best fine-tuned model saved!")


print("\n" + "=" * 60)
print("FINE-TUNING COMPLETE")
print("=" * 60)

print(
    f"Best validation accuracy: "
    f"{best_validation_accuracy:.2f}%"
)

print(
    "Model saved to: "
    "results/best_finetuned_model.pth"
)

print("=" * 60)