import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes, pretrained=True, device='cpu'):
    # MobileNetV2 backbone with a custom classifier
    backbone = models.mobilenet_v2(pretrained=pretrained)
    in_features = backbone.classifier[1].in_features
    backbone.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes)
    )
    return backbone.to(device)
