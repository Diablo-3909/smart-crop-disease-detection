import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# ======================
# CONFIG
# ======================
MODEL_PATH = "model/crop_disease_model.pth"
IMAGE_PATH = "test.jpg"   # put a test image here
IMG_SIZE = 224

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================
# LOAD MODEL
# ======================
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
class_names = checkpoint["class_names"]
num_classes = len(class_names)

model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)
model.load_state_dict(checkpoint["model_state"])
model = model.to(DEVICE)
model.eval()

# ======================
# IMAGE TRANSFORM
# ======================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ======================
# PREDICT
# ======================
def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img)
        probs = torch.softmax(output, dim=1)
        conf, pred = torch.max(probs, 1)

    return class_names[pred.item()], conf.item()

# ======================
# RUN
# ======================
if __name__ == "__main__":
    if not os.path.exists(IMAGE_PATH):
        print("❌ test.jpg not found")
    else:
        label, confidence = predict_image(IMAGE_PATH)
        print("Prediction:", label)
        print("Confidence:", f"{confidence*100:.2f}%")
