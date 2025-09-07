import torch
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import cv2
from torchvision import transforms
import matplotlib.pyplot as plt
import io
import base64

def create_preprocessing_visualization(image_path, img_size=224):
    """Create visualization of image preprocessing steps"""
    original_img = Image.open(image_path).convert('RGB')
    
    # Store preprocessing steps
    steps = []
    
    # Step 1: Original image
    steps.append({
        'name': 'Original Image',
        'image': original_img.copy(),
        'description': f'Original size: {original_img.size}'
    })
    
    # Step 2: Resize
    resized = original_img.resize((int(img_size * 1.15), int(img_size * 1.15)))
    steps.append({
        'name': 'Resized',
        'image': resized,
        'description': f'Resized to: {resized.size}'
    })
    
    # Step 3: Center crop
    left = (resized.width - img_size) // 2
    top = (resized.height - img_size) // 2
    cropped = resized.crop((left, top, left + img_size, top + img_size))
    steps.append({
        'name': 'Center Cropped',
        'image': cropped,
        'description': f'Cropped to: {img_size}x{img_size}'
    })
    
    # Step 4: Normalized (simulated visualization)
    # Convert to numpy for normalization visualization
    img_array = np.array(cropped).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    normalized_array = (img_array - mean) / std
    
    # Convert back to displayable format
    normalized_display = np.clip((normalized_array * std + mean) * 255, 0, 255).astype(np.uint8)
    normalized_img = Image.fromarray(normalized_display)
    steps.append({
        'name': 'Normalized',
        'image': normalized_img,
        'description': 'ImageNet normalization applied'
    })
    
    return steps

def create_augmentation_preview(image_path, img_size=224):
    """Create preview of different augmentation techniques"""
    original_img = Image.open(image_path).convert('RGB')
    original_img = original_img.resize((img_size, img_size))
    
    augmentations = []
    
    # Original
    augmentations.append({
        'name': 'Original',
        'image': original_img,
        'description': 'No augmentation'
    })
    
    # Horizontal flip
    flipped = original_img.transpose(Image.FLIP_LEFT_RIGHT)
    augmentations.append({
        'name': 'Horizontal Flip',
        'image': flipped,
        'description': 'Mirrored horizontally'
    })
    
    # Rotation
    rotated = original_img.rotate(15, expand=False, fillcolor=(255, 255, 255))
    augmentations.append({
        'name': 'Rotation (15°)',
        'image': rotated,
        'description': 'Rotated 15 degrees'
    })
    
    # Brightness adjustment
    enhancer = ImageEnhance.Brightness(original_img)
    brightened = enhancer.enhance(1.3)
    augmentations.append({
        'name': 'Brightness +30%',
        'image': brightened,
        'description': 'Increased brightness'
    })
    
    # Contrast adjustment
    enhancer = ImageEnhance.Contrast(original_img)
    contrasted = enhancer.enhance(1.2)
    augmentations.append({
        'name': 'Contrast +20%',
        'image': contrasted,
        'description': 'Increased contrast'
    })
    
    # Color jitter
    enhancer = ImageEnhance.Color(original_img)
    color_jittered = enhancer.enhance(1.2)
    augmentations.append({
        'name': 'Color Jitter',
        'image': color_jittered,
        'description': 'Enhanced saturation'
    })
    
    return augmentations

def image_to_base64(pil_image):
    """Convert PIL image to base64 string for web display"""
    buffer = io.BytesIO()
    pil_image.save(buffer, format='PNG')
    img_str = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

def analyze_image_quality(image_path):
    """Analyze image quality metrics"""
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Calculate metrics
    metrics = {}
    
    # Brightness (mean intensity)
    metrics['brightness'] = np.mean(gray)
    
    # Contrast (standard deviation)
    metrics['contrast'] = np.std(gray)
    
    # Sharpness (Laplacian variance)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    metrics['sharpness'] = laplacian.var()
    
    # Noise estimation (using high-pass filter)
    kernel = np.array([[-1,-1,-1], [-1,8,-1], [-1,-1,-1]])
    noise = cv2.filter2D(gray, -1, kernel)
    metrics['noise_level'] = np.std(noise)
    
    # Color distribution
    pil_img = Image.open(image_path).convert('RGB')
    img_array = np.array(pil_img)
    metrics['color_variance'] = {
        'red': np.var(img_array[:,:,0]),
        'green': np.var(img_array[:,:,1]),
        'blue': np.var(img_array[:,:,2])
    }
    
    return metrics

def get_model_interpretation(model, image_tensor, classes, device):
    """Get model interpretation using gradient-based methods"""
    model.eval()
    image_tensor.requires_grad_(True)
    
    # Forward pass
    output = model(image_tensor)
    probs = torch.nn.functional.softmax(output, dim=1)
    
    # Get prediction
    pred_class = torch.argmax(probs, dim=1).item()
    pred_prob = probs[0, pred_class].item()
    
    # Backward pass to get gradients
    model.zero_grad()
    probs[0, pred_class].backward()
    
    # Get gradients
    gradients = image_tensor.grad.data.abs()
    
    # Create saliency map
    saliency = torch.max(gradients, dim=1)[0].squeeze().cpu().numpy()
    
    return {
        'predicted_class': classes[pred_class] if classes else f'Class_{pred_class}',
        'confidence': pred_prob,
        'saliency_map': saliency
    }
