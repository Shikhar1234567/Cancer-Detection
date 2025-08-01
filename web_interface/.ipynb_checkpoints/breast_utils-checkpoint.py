import torch
from torchvision import transforms
from PIL import Image

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from models.breast_cnn import BreastClassifierCNN

IMAGE_SIZE = 224

def load_breast_model(model_path):
    model = BreastClassifierCNN()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model

def predict_breast(pil_img, model):
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])

    img_tensor = transform(pil_img).unsqueeze(0)
    with torch.no_grad():
        logits = model(img_tensor)[0]
        probs = torch.softmax(logits, dim=0)
        class_id = int(torch.argmax(probs))
        confidence = float(probs[class_id])
        return class_id, confidence
