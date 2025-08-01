import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import ImageDraw

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from models.simple_yolo import SimpleYOLO

IMAGE_SIZE = 224

def load_thyroid_model(model_path):
    model = SimpleYOLO()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model

def predict_thyroid(pil_img, model):
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    img_tensor = transform(pil_img).unsqueeze(0)
    with torch.no_grad():
        output = model(img_tensor)[0]  # shape: (5,)
        class_score = torch.sigmoid(output[0])  # class confidence in [0, 1]
        class_id = int(class_score >= 0.5)
        x1, y1, x2, y2 = map(int, output[1:].tolist())

    # Draw bounding box and label
    draw = ImageDraw.Draw(pil_img)
    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
    label_text = "Malignant" if class_id else "Benign"
    draw.text((x1, max(y1 - 10, 0)), label_text, fill="red")

    return pil_img, class_id, float(class_score)
