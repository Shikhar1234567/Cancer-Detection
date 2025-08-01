import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))  # Adds project root

from models.simple_yolo import SimpleYOLO

import torch
import cv2
import numpy as np
from PIL import Image, ImageDraw
from torchvision import transforms
from models.simple_yolo import SimpleYOLO  # Your model class

IMAGE_SIZE = 224

def load_thyroid_model(path):
    model = SimpleYOLO()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

def predict_thyroid(pil_img, model):
    # Get original image size for rescaling bounding box
    orig_w, orig_h = pil_img.size

    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    img_tensor = transform(pil_img).unsqueeze(0)

    # Run model
    with torch.no_grad():
        output = model(img_tensor)[0].numpy()

    # Class score from sigmoid activation
    class_score = torch.sigmoid(torch.tensor(output[0])).item()
    class_id = 1 if class_score > 0.5 else 0

    # Get and scale bounding box coordinates
    x1, y1, x2, y2 = output[1:]
    x1 = int(x1 * orig_w / 224)
    y1 = int(y1 * orig_h / 224)
    x2 = int(x2 * orig_w / 224)
    y2 = int(y2 * orig_h / 224)

    # Draw box and label
    draw = ImageDraw.Draw(pil_img)
    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
    label = "Malignant" if class_id == 1 else "Benign"
    draw.text((x1, y1 - 10), label, fill="red")

    return pil_img, class_id, class_score

