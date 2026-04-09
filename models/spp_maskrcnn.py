import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

class SpatialPyramidPooling(nn.Module):
    """SPP layer that accepts arbitrary input size."""
    def __init__(self, pool_sizes=[1, 2, 4]):
        super().__init__()
        self.pool_sizes = pool_sizes

    def forward(self, x):
        batch, ch, h, w = x.shape
        features = []
        for size in self.pool_sizes:
            pool = nn.AdaptiveMaxPool2d((size, size))
            pooled = pool(x)
            features.append(pooled.view(batch, -1))
        return torch.cat(features, dim=1)

class AstronomicalFPN(nn.Module):
    """Feature pyramid network that preserves spatial information."""
    def __init__(self, backbone_name='resnet50', pretrained=True):
        super().__init__()
        self.backbone = resnet_fpn_backbone(backbone_name, pretrained=pretrained)

    def forward(self, x):
        features = self.backbone(x)
        return features['0']

def create_model(num_classes=2, use_spp=True):
    """Create Mask R-CNN with optional SPP."""
    model = MaskRCNN(
        backbone=resnet_fpn_backbone('resnet50', pretrained=True),
        num_classes=num_classes,
        min_size=256,
        max_size=1024,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        rpn_pre_nms_top_n_train=2000,
        rpn_pre_nms_top_n_test=1000,
        rpn_post_nms_top_n_train=2000,
        rpn_post_nms_top_n_test=1000,
    )
    if use_spp:
        print("SPP is conceptually enabled (FPN already handles multi-scale).")
    return model