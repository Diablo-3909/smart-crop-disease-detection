import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import os

# ======================
# CONFIG
# ======================
MODEL_PATH = "model/crop_disease_model.pth"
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
# TRANSFORMS
# ======================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ======================
# SEVERITY (RULE-BASED)
# ======================
def estimate_severity(pil_img):
    img = np.array(pil_img)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
    affected = np.sum(thresh == 255)
    total = thresh.size
    pct = (affected / total) * 100

    if pct < 10:
        return "Low"
    elif pct < 30:
        return "Medium"
    else:
        return "High"

# ======================
# RECOMMENDATIONS
# ======================
RECOMMEND = {
    "blight": {
        "Low": "Remove affected leaves",
        "Medium": "Apply recommended fungicide",
        "High": "Crop rotation + fungicide spray"
    },
    "rust": {
        "Low": "Monitor crop regularly",
        "Medium": "Use sulfur-based fungicide",
        "High": "Immediate fungicide + spacing control"
    },
    "gray_leaf_spot": {
        "Low": "Improve air circulation",
        "Medium": "Apply fungicide",
        "High": "Resistant varieties + fungicide"
    },
    "healthy": {
        "Low": "Crop is healthy. Maintain practices",
        "Medium": "Crop is healthy. Maintain practices",
        "High": "Crop is healthy. Maintain practices"
    }
}

# ======================
# PREDICT
# ======================
def predict(pil_img):
    img = transform(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(img)
        probs = torch.softmax(out, dim=1)
        conf, pred = torch.max(probs, 1)
    return class_names[pred.item()], conf.item()

# ======================
# STREAMLIT UI
# ======================
st.set_page_config(page_title="Smart Crop Disease Detector", layout="centered")
st.title("🌱 Smart Crop Disease & Nutrient Detector")

uploaded = st.file_uploader("Upload maize leaf image", type=["jpg", "png", "jpeg"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    label, confidence = predict(image)
    severity = estimate_severity(image)

    st.success(f"Prediction: {label}")
    st.info(f"Confidence: {confidence*100:.2f}%")
    st.warning(f"Severity: {severity}")

    st.subheader("Recommendation")
    st.write(RECOMMEND.get(label, {}).get(severity, "No recommendation available"))
