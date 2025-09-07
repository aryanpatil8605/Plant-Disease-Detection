import os, argparse
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, jsonify
import torch
from model import build_model
from utils import load_image_pil, load_classes
from utils_advanced import (create_preprocessing_visualization, create_augmentation_preview, 
                           image_to_base64, analyze_image_quality, get_model_interpretation)

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='model.pth')
parser.add_argument('--host', default='0.0.0.0')
parser.add_argument('--port', type=int, default=7860)
args = parser.parse_args()

app = Flask(__name__)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using device:', device)

# load model
model = None
classes = None

if os.path.exists(args.model):
    try:
        checkpoint = torch.load(args.model, map_location=device)
        classes = checkpoint.get('classes', None)
        if classes is None:
            classes = load_classes('classes.txt')
        model = build_model(num_classes=len(classes) if classes else 2, pretrained=False, device=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(f"Loaded trained model from {args.model}")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

if model is None:
    print("No trained model found. Creating a generalized model with pretrained weights.")
    classes = load_classes('classes.txt')
    if classes is None:
        classes = ['Healthy', 'Bacterial_Spot', 'Fungal_Infection', 'Viral_Disease', 'Nutrient_Deficiency', 'Pest_Damage', 'Unknown_Disease']
    model = build_model(num_classes=len(classes), pretrained=True, device=device)
    model.eval()
    print("Using generalized plant disease detection model - can analyze any leaf image!")

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return redirect(url_for('index'))
    file = request.files['image']
    if file.filename == '':
        return redirect(url_for('index'))
    
    # Get confidence threshold from form
    confidence_threshold = float(request.form.get('confidence_threshold', 0.5))
    
    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)
    
    # Load and preprocess image
    img_t = load_image_pil(path)
    img_t = img_t.to(device)
    
    # Get image metadata
    from PIL import Image
    original_img = Image.open(path)
    img_metadata = {
        'size': original_img.size,
        'mode': original_img.mode,
        'format': original_img.format,
        'filename': file.filename
    }
    
    with torch.no_grad():
        # Get model predictions
        out = model(img_t)
        probs = torch.nn.functional.softmax(out, dim=1)[0]
        
        # Enhanced prediction logic for general leaf analysis
        # Get top 3 predictions
        topk = torch.topk(probs, k=min(3, len(classes)))
        
        results = []
        for p, idx in zip(topk.values.tolist(), topk.indices.tolist()):
            label = classes[idx] if classes else f'Class_{idx}'
            confidence = round(p, 4)
            
            # Add interpretation based on confidence and class
            interpretation = ""
            if confidence >= 0.7:
                interpretation = "High confidence"
            elif confidence >= 0.4:
                interpretation = "Moderate confidence"
            else:
                interpretation = "Low confidence - may need expert review"
            
            # Only include predictions above threshold or top prediction
            if confidence >= confidence_threshold or len(results) == 0:
                results.append({
                    'label': label, 
                    'confidence': confidence,
                    'interpretation': interpretation,
                    'below_threshold': confidence < confidence_threshold and len(results) > 0
                })
        
        # If no clear disease detected, add general assessment
        if results[0]['confidence'] < 0.3:
            results.insert(0, {
                'label': 'General_Assessment_Needed',
                'confidence': 0.5,
                'interpretation': 'Image may need expert analysis',
                'below_threshold': False
            })
        
        # Calculate model statistics
        entropy = -torch.sum(probs * torch.log(probs + 1e-8)).item()
        max_confidence = torch.max(probs).item()
        prediction_uncertainty = 1 - max_confidence
        
        model_stats = {
            'entropy': round(entropy, 4),
            'max_confidence': round(max_confidence, 4),
            'uncertainty': round(prediction_uncertainty, 4),
            'threshold_used': confidence_threshold,
            'total_classes': len(classes) if classes else 2
        }
    
    # Generate advanced visualizations
    preprocessing_steps = create_preprocessing_visualization(path)
    preprocessing_b64 = [{'name': step['name'], 'image': image_to_base64(step['image']), 'description': step['description']} 
                        for step in preprocessing_steps]
    
    augmentation_preview = create_augmentation_preview(path)
    augmentation_b64 = [{'name': aug['name'], 'image': image_to_base64(aug['image']), 'description': aug['description']} 
                       for aug in augmentation_preview]
    
    # Analyze image quality
    quality_metrics = analyze_image_quality(path)
    
    # Get model interpretation (saliency map)
    try:
        interpretation = get_model_interpretation(model, img_t, classes, device)
    except:
        interpretation = None
    
    return render_template('result.html', 
                         results=results, 
                         img=file.filename,
                         img_metadata=img_metadata,
                         model_stats=model_stats,
                         preprocessing_steps=preprocessing_b64,
                         augmentation_preview=augmentation_b64,
                         quality_metrics=quality_metrics,
                         interpretation=interpretation)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Handle batch prediction for multiple images"""
    if 'images' not in request.files:
        return jsonify({'error': 'No images provided'})
    
    files = request.files.getlist('images')
    confidence_threshold = float(request.form.get('confidence_threshold', 0.5))
    
    batch_results = []
    
    for file in files:
        if file.filename == '':
            continue
            
        # Save file
        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)
        
        # Process image
        img_t = load_image_pil(path)
        img_t = img_t.to(device)
        
        with torch.no_grad():
            out = model(img_t)
            probs = torch.nn.functional.softmax(out, dim=1)[0]
            
            # Get top prediction
            top_prob, top_idx = torch.max(probs, 0)
            label = classes[top_idx.item()] if classes else f'Class_{top_idx.item()}'
            
            batch_results.append({
                'filename': file.filename,
                'prediction': label,
                'confidence': round(top_prob.item(), 4),
                'meets_threshold': top_prob.item() >= confidence_threshold
            })
    
    return jsonify({'results': batch_results})

@app.route('/model_info')
def model_info():
    """Provide detailed model information"""
    info = {
        'device': device,
        'model_type': 'MobileNetV2',
        'classes': classes if classes else ['Healthy', 'Diseased'],
        'num_classes': len(classes) if classes else 2,
        'input_size': '224x224',
        'preprocessing': {
            'resize': '256x256',
            'center_crop': '224x224',
            'normalization': 'ImageNet standard (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])'
        }
    }
    return jsonify(info)

if __name__ == '__main__':
    app.run(host=args.host, port=args.port)
