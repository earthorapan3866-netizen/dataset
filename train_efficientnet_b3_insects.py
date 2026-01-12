# train_efficientnet_b3_insects.py
# เทรน EfficientNet-B3 จำแนกแมลง/รัง 15 ชนิด

import time
import copy
from pathlib import Path
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b3, EfficientNet_B3_Weights

from sklearn.metrics import classification_report, confusion_matrix

# ค่ามาตรฐานของ ImageNet (ใช้ normalize รูป)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ------------------------ ข้อมูลคลาส 15 ชนิด ------------------------ #
CLASS_INFO = [
    {"folder": "Apis_cerana",              "thai": "ผึ้งโพรง",               "latin": "Apis cerana",               "english": "Eastern honey bee",          "aliases": ["Asiatic honey bee"]},
    {"folder": "Apis_dorsata",             "thai": "ผึ้งหลวง",               "latin": "Apis dorsata",              "english": "Giant honey bee",            "aliases": ["rock bee"]},
    {"folder": "Apis_florea",              "thai": "ผึ้งมิ้ม",                "latin": "Apis florea",               "english": "Dwarf honey bee",            "aliases": []},
    {"folder": "Apis_mellifera",           "thai": "ผึ้งยุโรป",               "latin": "Apis mellifera",            "english": "Western honey bee",          "aliases": ["European honey bee"]},
    {"folder": "Phimenes_flavopictus",     "thai": "ต่อจิ๋วท้องสีเหลือง",    "latin": "Phimenes flavopictus",      "english": "Painted potter wasp",        "aliases": []},
    {"folder": "Polistes_brunus",          "thai": "ต่อกระดาษสีน้ำตาล",     "latin": "Polistes_brunus",           "english": "Brown paper wasp",           "aliases": []},
    {"folder": "Polistes_olivaceus",       "thai": "แตนเหลืองโอเรียนทัล",   "latin": "Polistes olivaceus",        "english": "Oriental yellow paper wasp", "aliases": []},
    {"folder": "Polistes_stigma",          "thai": "ต่อหัวดำ",               "latin": "Polistes stigma",           "english": "Tropical paper wasp",        "aliases": []},
    {"folder": "Sceliphron_madraspatanum", "thai": "แตนปั้นหม้อ",           "latin": "Sceliphron madraspatanum",  "english": "Mud dauber wasp",            "aliases": []},
    {"folder": "Tetragonula_pagdeni",      "thai": "ชันโรงปากเด่น",          "latin": "Tetragonula pagdeni",       "english": "Pagden's stingless bee",     "aliases": ["stingless bee"]},
    {"folder": "Vespa_affinis",            "thai": "ต่อหัวเสือ",             "latin": "Vespa affinis",             "english": "Lesser banded hornet",       "aliases": []},
    {"folder": "Vespa_analis",             "thai": "ต่อปลายเหลือง",         "latin": "Vespa analis",              "english": "Yellow-vented hornet",       "aliases": []},
    {"folder": "Vespa_orientalis",         "thai": "แตนต่อรัง",              "latin": "Vespa orientalis",          "english": "Oriental hornet",            "aliases": []},
    {"folder": "Vespa_simillima",          "thai": "ต่อซิมิลิมา",           "latin": "Vespa simillima",           "english": "Yellow hornet",              "aliases": []},
    {"folder": "Vespa_tropica",            "thai": "ต่อหลวง",                "latin": "Vespa tropica",             "english": "Greater banded hornet",      "aliases": []},
]


# ------------------------ สร้าง DataLoader ------------------------ #
def create_dataloaders(data_dir: Path, batch_size: int, num_workers: int = 0):
    data_dir = Path(data_dir)
    train_dir = data_dir / "train"
    val_dir   = data_dir / "val"
    test_dir  = data_dir / "test"

    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(f"ต้องมีโฟลเดอร์ train/ และ val/ อยู่ใน {data_dir.resolve()}")

    mean = IMAGENET_MEAN
    std  = IMAGENET_STD

    image_size = 300
    resize_size = 320

    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_ds = datasets.ImageFolder(str(train_dir), transform=train_tfms)
    val_ds   = datasets.ImageFolder(str(val_dir),   transform=eval_tfms)

    test_ds = None
    if test_dir.is_dir():
        test_ds = datasets.ImageFolder(str(test_dir), transform=eval_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = None
    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                 num_workers=num_workers, pin_memory=True)

    folder_to_meta = {c["folder"]: c for c in CLASS_INFO}
    class_names = train_ds.classes
    class_meta_by_index = []
    for folder in class_names:
        meta = folder_to_meta.get(
            folder,
            {"folder": folder, "thai": folder, "latin": "", "english": "", "aliases": []}
        )
        class_meta_by_index.append(meta)

    return train_loader, val_loader, test_loader, class_names, class_meta_by_index


# ------------------------ สร้าง EfficientNet-B3 ------------------------ #
def create_model(num_classes: int, freeze_backbone: bool = False):
    weights = EfficientNet_B3_Weights.IMAGENET1K_V1
    model = efficientnet_b3(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("classifier."):
                param.requires_grad = False

    return model


# ------------------------ เทรน/Evaluate 1 epoch ------------------------ #
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss, running_correct, total = 0.0, 0, 0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, running_correct / total

@torch.no_grad()
def eval_one_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss, running_correct, total = 0.0, 0, 0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, running_correct / total


# ------------------------ Evaluate และโชว์ Confusion Matrix ------------------------ #
@torch.no_grad()
def evaluate_on_test(model, dataloader, device, class_names, class_meta):
    if dataloader is None:
        return
    model.eval()
    all_labels, all_preds = [], []
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    print("\n=== Confusion Matrix (test set) ===")
    print(confusion_matrix(all_labels, all_preds))

    print("\n=== Mapping index → ชื่อไทย / English ===")
    for idx, meta in enumerate(class_meta):
        print(f"[{idx}] {meta['thai']}  |  {meta['english']}  ({meta['folder']})")


# ------------------------ main ------------------------ #
def main():
    class Args:
        data_dir = "../insect_dataset_split"  # ถอยออกไป 1 ชั้นเพื่อหาโฟลเดอร์รูป
        epochs = 20
        batch_size = 8
        lr = 1e-4
        num_workers = 0 
        freeze_backbone = False
        output = "efficientnet_b3_insects_best.pt"

    args = Args()
    data_dir = Path(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("---------------------------------------")
    print(f" เริ่มระบบ... ใช้ Device: {device}")

    try:
        train_loader, val_loader, test_loader, class_names, class_meta = create_dataloaders(
            data_dir=data_dir, batch_size=args.batch_size, num_workers=args.num_workers
        )
    except FileNotFoundError as e:
        print(f"{e}")
        return

    num_classes = len(class_names)
    print(f" ตรวจพบแมลงทั้งหมด: {num_classes} ชนิด")

    model = create_model(num_classes=num_classes, freeze_backbone=args.freeze_backbone)
    model.to(device)

    # เตรียมตัวแปรเก็บค่า Weight ที่ดีที่สุด (แก้เส้นเหลือง)
    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print("การเทรน (Training Start)...")
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_one_epoch(model, val_loader, criterion, device)
        scheduler.step()

        print(f"Epoch [{epoch+1}/{args.epochs}] -> Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            print(f" อัปเดตโมเดลที่ดีที่สุด (Val Acc: {best_val_acc:.4f})")

    print("\n✨ เทรนเสร็จสมบูรณ์")
    
    # โหลด Weight ที่ดีที่สุดและเซฟ
    model.load_state_dict(best_model_wts)
    save_path = Path(args.output)
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "class_meta": class_meta,
        "num_classes": num_classes,
    }, save_path)
    print(f" บันทึกโมเดลเรียบร้อยที่: {save_path.resolve()}")

    # แสดง Confusion Matrix ทันทีแบบที่คุณต้องการ
    if test_loader is not None:
        print("\n กำลังประเมินผลบน Test Set...")
        evaluate_on_test(model, test_loader, device, class_names, class_meta)
    else:
        print("\n แสดงผลประเมินจาก Validation Set...")
        evaluate_on_test(model, val_loader, device, class_names, class_meta)

if __name__ == "__main__":
    main()