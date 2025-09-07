import argparse, os, time
import torch
from torch import nn, optim
from torchvision import datasets
from torch.utils.data import DataLoader
from model import build_model
import utils
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', required=True, help='Folder with train/ and val/ subfolders')
parser.add_argument('--img_size', type=int, default=224)
parser.add_argument('--batch_size', type=int, default=16)
parser.add_argument('--epochs', type=int, default=10)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--model_out', default='model.pth')
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using device:', device)

train_t, val_t = utils.get_transforms(args.img_size)
train_ds = datasets.ImageFolder(os.path.join(args.data_dir,'train'), transform=train_t)
val_ds = datasets.ImageFolder(os.path.join(args.data_dir,'val'), transform=val_t)

train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

classes = train_ds.classes
print('Classes:', classes)
utils.save_classes(classes, 'classes.txt')

model = build_model(num_classes=len(classes), pretrained=True, device=device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=args.lr)

best_val_acc = 0.0
for epoch in range(1, args.epochs+1):
    model.train()
    running_loss = 0.0
    pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs} - train')
    for imgs, labels in pbar:
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        pbar.set_postfix(loss=loss.item())

    # validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            _, preds = torch.max(outputs,1)
            correct += (preds==labels).sum().item()
            total += labels.size(0)
    val_acc = correct / total if total>0 else 0
    print(f'Epoch {epoch} finished. Val accuracy: {val_acc:.4f}')

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({'model_state_dict': model.state_dict(), 'classes': classes}, args.model_out)
        print('Saved improved model to', args.model_out)

print('Training complete. Best val acc:', best_val_acc)
