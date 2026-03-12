import torch
import torch.nn as nn
from torchvision import models


class CNNClassifier(nn.Module):
    def __init__(self, num_classes: int = 10, freeze_backbone: bool = True):
        super().__init__()

        # ResNet18 preentrenado en ImageNet
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        if freeze_backbone:
            for param in backbone.parameters():
                param.requires_grad = False

        # Sustituimos la cabeza final
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def unfreeze_backbone(self):
        """Descongela todo para fine-tuning en la segunda fase."""
        for param in self.model.parameters():
            param.requires_grad = True