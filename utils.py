import os
from PIL import Image
import torch
from torchvision import transforms


def get_transforms(img_size=224):
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.1,0.1,0.1,0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    val_transforms = transforms.Compose([
        transforms.Resize(int(img_size*1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return train_transforms, val_transforms


def load_image_pil(path, img_size=224):
    img = Image.open(path).convert('RGB')
    _, val_t = get_transforms(img_size)
    return val_t(img).unsqueeze(0)  # batch 1


def save_classes(classes, fname='classes.txt'):
    with open(fname,'w') as f:
        for c in classes:
            f.write(str(c)+'\n')


def load_classes(fname='classes.txt'):
    if not os.path.exists(fname):
        return None
    with open(fname) as f:
        return [l.strip() for l in f.readlines() if l.strip()]
