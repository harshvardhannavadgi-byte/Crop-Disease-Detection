import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# ============================================================
# SETTINGS
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "results/best_finetuned_model.pth"

# Change this later to the image you want to test
IMAGE_PATH = "test_image.jpg"

CLASS_NAMES = [
    "Chilli_Healthy",
    "Chilli_White_Spot",
    "Cotton_Bacterial_Blight",
    "Cotton_Curl_Virus",
    "Cotton_Healthy",
    "Groundnut_Healthy",
    "Groundnut_Late_Leaf_Spot",
    "Rice_Brown_Spot",
    "Rice_Healthy",
    "Rice_Leaf_Blast",
    "Tomato_Healthy",
    "Tomato_Leaf_Blight",
    "Tomato_Septoria_Leaf_Spot",
    "Wheat_Brown_Rust",
    "Wheat_Healthy",
    "Wheat_Yellow_Rust"
]

# ============================================================
# CHECK IMAGE
# ============================================================

if not os.path.exists(IMAGE_PATH):
    print("ERROR: Image not found!")
    print(f"Please put your image here:")
    print(os.path.abspath(IMAGE_PATH))
    exit()

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("LOADING MODEL")
print("=" * 60)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = models.resnet50(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(CLASS_NAMES)
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully!")
print("Device:", DEVICE)

# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================================
# LOAD IMAGE
# ============================================================

image = Image.open(IMAGE_PATH).convert("RGB")

input_tensor = transform(image)
input_tensor = input_tensor.unsqueeze(0)
input_tensor = input_tensor.to(DEVICE)

# ============================================================
# PREDICTION
# ============================================================

with torch.no_grad():
    output = model(input_tensor)

    probabilities = torch.softmax(output, dim=1)

    confidence, predicted_class = torch.max(
        probabilities,
        dim=1
    )

predicted_class = predicted_class.item()
confidence = confidence.item() * 100

# ============================================================
# RESULT
# ============================================================

print()
print("=" * 60)
print("PREDICTION RESULT")
print("=" * 60)

print("Predicted Class :", CLASS_NAMES[predicted_class])
print(f"Confidence      : {confidence:.2f}%")

print("=" * 60)
