# predict_insect.py
# โหลดโมเดลที่เทรนไว้ และทำนายรูปเดี่ยว

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from PIL import Image

# ค่า normalize ของ ImageNet (แบบเดียวกับตอนเทรน)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def create_model(num_classes: int):
    """สร้าง EfficientNet-B3 แล้วเปลี่ยนหัวให้ตรงกับจำนวนคลาส"""
    weights = EfficientNet_B3_Weights.IMAGENET1K_V1
    model = efficientnet_b3(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def load_model(checkpoint_path: Path, device: torch.device):
    """โหลด checkpoint (.pt) ที่เราเซฟไว้จากตอนเทรน"""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    num_classes = checkpoint["num_classes"]
    class_names = checkpoint["class_names"]       # ชื่อโฟลเดอร์
    class_meta  = checkpoint.get("class_meta", [])  # ข้อมูลชื่อไทย/อังกฤษ (ถ้ามี)

    model = create_model(num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, class_names, class_meta


def predict_image(model, image_path: Path, device: torch.device, class_meta):
    """ทำนายรูปเดี่ยว และพิมพ์ผลสวย ๆ"""
    mean = IMAGENET_MEAN
    std  = IMAGENET_STD
    image_size = 300
    resize_size = 320

    tfm = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    img = Image.open(image_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, 1)

    pred_idx = int(pred_idx.item())
    conf = float(conf.item())

    # ถ้าเรามี class_meta จากตอนเทรน ใช้ชื่อไทย/อังกฤษโชว์ได้เลย
    if class_meta and 0 <= pred_idx < len(class_meta):
        meta = class_meta[pred_idx]
        thai   = meta.get("thai", meta.get("folder", ""))
        eng    = meta.get("english", "")
        latin  = meta.get("latin", "")
        folder = meta.get("folder", "")
    else:
        thai = ""
        eng = ""
        latin = ""
        folder = str(pred_idx)

    print(f"\nไฟล์รูป: {image_path}")
    print(f"ทำนายเป็น class index: {pred_idx}")
    print(f"โฟลเดอร์/ชื่อคลาส: {folder}")
    if thai or eng or latin:
        print(f"ชื่อไทย: {thai}")
        print(f"ชื่ออังกฤษ: {eng}")
        print(f"ชื่อวิทยาศาสตร์: {latin}")
    print(f"ความมั่นใจ (probability): {conf:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Predict insect/nest class from one image")
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="path ไปยังไฟล์โมเดล .pt (เช่น efficientnet_b3_insects_best.pt)",
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="path ไปยังรูปที่อยากทดสอบ",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ckpt_path = Path(args.weights)
    img_path  = Path(args.image)

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์โมเดล: {ckpt_path}")
    if not img_path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์รูป: {img_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("ใช้ device:", device)

    model, class_names, class_meta = load_model(ckpt_path, device)
    print("โหลดโมเดลสำเร็จ มีคลาสทั้งหมด:", len(class_names))

    predict_image(model, img_path, device, class_meta)


if __name__ == "__main__":
    main()
