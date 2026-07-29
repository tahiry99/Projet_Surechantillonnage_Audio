import torch
import torch.nn as nn
import timm

class AudioPANNsModel(nn.Module):
    """
    Backbone audio pré-entraîné à l'aide de timm (ex: EfficientNet-B0 ou ConvNeXt).
    Adapté aux spectrogrammes mono-canal.
    """
    def __init__(self, model_name='efficientnet_b0', num_classes=50, pretrained=True):
        super().__init__()
        # Chargement du modèle depuis timm
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=1,          # Canal unique pour le spectrogramme
            num_classes=num_classes
        )

    def forward(self, x):
        return self.backbone(x)