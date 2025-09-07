import argparse, torch
from utils import load_image_pil, load_classes
from model import build_model

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
parser.add_argument('--image', required=True)
parser.add_argument('--img_size', type=int, default=224)
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
# load classes from model file if possible
try:
    data = torch.load(args.model, map_location=device)
    classes = data.get('classes', None)
except Exception:
    classes = load_classes('classes.txt')

if classes is None:
    print('Could not find class names. Provide classes.txt or a model with classes saved.')

model = build_model(num_classes=len(classes) if classes else 2, pretrained=False, device=device)
checkpoint = torch.load(args.model, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

img_t = load_image_pil(args.image, img_size=args.img_size).to(device)
with torch.no_grad():
    out = model(img_t)
    probs = torch.nn.functional.softmax(out, dim=1)[0]
    top_prob, top_idx = torch.max(probs, 0)
    idx = int(top_idx.item())
    prob = float(top_prob.item())
    if classes:
        print('Predicted:', classes[idx], 'confidence:', prob)
    else:
        print('Predicted index:', idx, 'confidence:', prob)
