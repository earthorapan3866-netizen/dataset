import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np

# --- 1. ตั้งค่า Config ให้ตรงกับตอนเทรน ---
DATA_DIR = "../insect_dataset_split"  # โฟลเดอร์รูปภาพ (เช็คว่าถูกต้อง)
MODEL_PATH = "efficientnet_b3_insects_best.pt" # ไฟล์โมเดลที่เทรนเสร็จแล้ว
BATCH_SIZE = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ค่ามาตรฐาน ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def create_model(num_classes):
    weights = EfficientNet_B3_Weights.IMAGENET1K_V1
    model = efficientnet_b3(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

def get_test_loader(data_dir):
    data_dir = Path(data_dir)
    test_dir = data_dir / "test"
    
    # ถ้าไม่มีโฟลเดอร์ test ให้ใช้ val แทน
    if not test_dir.exists():
        print(f" ไม่พบโฟลเดอร์ test/ จะใช้โฟลเดอร์ val/ แทน...")
        test_dir = data_dir / "val"

    eval_tfms = transforms.Compose([
        transforms.Resize(320),
        transforms.CenterCrop(300),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tfms)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return test_loader, test_ds.classes

def plot_confusion_matrix(model, dataloader, class_names, device):
    model.eval()
    all_preds = []
    all_labels = []

    print("กำลังประมวลผลข้อมูลเพื่อสร้างกราฟ...")
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # สร้าง Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # วาดกราฟ Heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    
    plt.ylabel('ของจริง (Actual)')
    plt.xlabel('ที่โมเดลทาย (Predicted)')
    plt.title('Confusion Matrix (Insects Classification)')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # บันทึกไฟล์
    filename = 'confusion_matrix_heatmap.png'
    plt.savefig(filename)
    print(f"บันทึกรูปกราฟเรียบร้อยแล้วที่: {filename}")
    plt.show()

def main():
    print(f"เริ่มทำงาน... (Device: {DEVICE})")
    
    if not Path(MODEL_PATH).exists():
        print(f"หาไฟล์โมเดล {MODEL_PATH} ไม่เจอ! กรุณาเช็คชื่อไฟล์")
        return

    # 1. โหลดข้อมูล
    try:
        test_loader, class_names = get_test_loader(DATA_DIR)
    except Exception as e:
        print(f"Error โหลดข้อมูล: {e}")
        return

    # 2. โหลดโมเดล
    print("กำลังโหลดโมเดล...")
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    
    # เช็คจำนวนคลาสให้ตรงกัน
    num_classes = len(class_names)
    saved_num_classes = checkpoint.get('num_classes', num_classes) # ดึงค่าจากไฟล์ถ้ามี
    
    model = create_model(saved_num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)

    # 3. วาดกราฟ
    plot_confusion_matrix(model, test_loader, class_names, DEVICE)

if __name__ == "__main__":
    main()