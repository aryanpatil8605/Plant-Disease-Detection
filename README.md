# Plant Disease Detection — PyTorch + Flask (No TensorFlow, No Gradio)

**Important:** Place the Kaggle dataset folder inside the project root as `dataset/` before training. The code expects `dataset/` to contain subfolders per class (ImageFolder style) or you can run `prepare_data.py` to create `dataset/train` and `dataset/val` splits.

## What I built
- Training pipeline using PyTorch + torchvision (transfer learning with MobileNetV2).
- Flask web app with a neat HTML/CSS front-end (no Gradio).
- CLI predict script and utilities.
- Model saved as `model.pth` and `classes.txt` for readable labels.

## Quick setup (bash)
```bash
# 1) create & activate venv (Linux/macOS)
python3 -m venv venv
source venv/bin/activate

# 2) install packages
pip install --upgrade pip
pip install -r requirements.txt

# 3) Prepare dataset
# Put your Kaggle dataset folder at ./dataset
# If dataset has class subfolders, it's ready for ImageFolder.
# If it's a single folder or needs splitting, use prepare_data.py:
python prepare_data.py --src dataset --dst dataset_split --val_pct 0.2
# then use dataset_split as --data_dir

# 4) Train (example)
python train.py --data_dir dataset_split --epochs 8 --batch_size 16 --model_out model.pth --img_size 224

# 5) Run web app
python app.py --model model.pth --port 7860

# 6) Predict single image (CLI)
python predict.py --model model.pth --image path/to/image.jpg

```

## Files of interest
- `train.py` — train with transfer learning (MobileNetV2) and save best model.
- `model.py` — builds the PyTorch model wrapper.
- `utils.py` — preprocessing helpers, class I/O.
- `prepare_data.py` — split dataset into train/val folders.
- `app.py` — Flask app with HTML/CSS UI in `templates/` and `static/`.
- `predict.py` — command-line predictor.
- `templates/index.html`, `static/style.css` — front-end files.
- `requirements.txt` — pip dependencies.

## Notes & Tips
- Use a GPU for faster training. The script automatically uses CUDA if available.
- If you want a smaller mobile model, replace `mobilenet_v2` with `efficientnet_b0` (adjust code accordingly).
- After training, `classes.txt` will be written automatically. Keep it near the model for predictions.
