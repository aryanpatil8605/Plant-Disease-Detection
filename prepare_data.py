"""
Split dataset of class-subfolders into train/val folders (ImageFolder style).
Usage: python prepare_data.py --src dataset --dst dataset_split --val_pct 0.2
"""
import os, argparse, random, shutil

parser = argparse.ArgumentParser()
parser.add_argument('--src', required=True)
parser.add_argument('--dst', required=True)
parser.add_argument('--val_pct', type=float, default=0.2)
args = parser.parse_args()

src = args.src
dst = args.dst
val_pct = args.val_pct

if os.path.exists(dst):
    print('Destination exists; remove or choose another path')
    exit(1)

os.makedirs(dst, exist_ok=True)

for cls in os.listdir(src):
    cls_dir = os.path.join(src, cls)
    if not os.path.isdir(cls_dir):
        continue
    imgs = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg','.png','.jpeg'))]
    random.shuffle(imgs)
    cut = int(len(imgs)*(1-val_pct))
    train = imgs[:cut]
    val = imgs[cut:]
    for subset, names in [('train', train), ('val', val)]:
        out_dir = os.path.join(dst, subset, cls)
        os.makedirs(out_dir, exist_ok=True)
        for n in names:
            shutil.copy(os.path.join(cls_dir,n), os.path.join(out_dir,n))

print('Done splitting into', dst)
