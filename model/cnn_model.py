"""
CNN Model for DeepFake Detection
Uses EfficientNet-B0 as backbone (Transfer Learning)
Binary Classification: Real (0) vs Fake (1)
"""

import torch
import torch.nn as nn
from torchvision import models


class DeepFakeCNN(nn.Module):
    """
    EfficientNet-B0 backbone with custom classification head.
    Pretrained on ImageNet → Fine-tuned for deepfake detection.
    """

    def __init__(self, num_classes=2, pretrained=True):
        super(DeepFakeCNN, self).__init__()

        # Load pretrained EfficientNet-B0
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)

        # Replace the classifier head for binary classification
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)


def build_model(pretrained=True):
    """Build and return the model."""
    model = DeepFakeCNN(num_classes=2, pretrained=pretrained)
    return model


def get_model_summary(model):
    """Print total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters     : {total:,}")
    print(f"Trainable Parameters : {trainable:,}")
