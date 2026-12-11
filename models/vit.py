from torch import nn
from torchvision.models import ViT_B_16_Weights, vit_b_16


VIT_WEIGHTS = ViT_B_16_Weights.IMAGENET1K_V1


def create_vit(num_classes=120, *, weights=VIT_WEIGHTS):
    model = vit_b_16(weights=weights)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model
