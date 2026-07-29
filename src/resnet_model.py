import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class AudioResNet18(nn.Module):
    def __init__(self, num_classes=50, pretrained=True):
        super(AudioResNet18, self).__init__()
        
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = resnet18(weights=weights)
        
        # Adaptation du premier conv layer pour accepter 1 canal au lieu de 3 (optionnel)
        # Ou duplication de canaux dans le forward
        self.resnet.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        
        # Remplacement de la couche fully connected finale
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)