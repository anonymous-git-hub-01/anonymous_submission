import torch
import torch.nn as nn
from torchvision import models

def build_backbone(backbone_name: str):
    """
    Returns:
      backbone: nn.Module mapping image -> feature map [B,C,H,W]
      feat_dim: C
    """
    name = backbone_name.lower()

    # ---- ResNet ----
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        feat_dim = 2048
        backbone = nn.Sequential(
            m.conv1, m.bn1, m.relu, m.maxpool,
            m.layer1, m.layer2, m.layer3, m.layer4
        )
        return backbone, feat_dim

    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        feat_dim = 512
        backbone = nn.Sequential(
            m.conv1, m.bn1, m.relu, m.maxpool,
            m.layer1, m.layer2, m.layer3, m.layer4
        )
        return backbone, feat_dim

    # ---- ConvNeXt ----
    if name in ["convnext_tiny", "convnext_small", "convnext_base", "convnext_large"]:
        m = getattr(models, name)(weights="DEFAULT")
        backbone = m.features
        feat_dim = m.classifier[2].in_features
        return backbone, feat_dim

    # ---- EfficientNet / EfficientNetV2 ----
    if name in [
        "efficientnet_v2_s", "efficientnet_v2_m", "efficientnet_v2_l",
        "efficientnet_b0", "efficientnet_b1", "efficientnet_b2",
        "efficientnet_b3", "efficientnet_b4", "efficientnet_b5",
        "efficientnet_b6", "efficientnet_b7"
    ]:
        m = getattr(models, name)(weights="DEFAULT")
        backbone = m.features
        feat_dim = m.classifier[1].in_features
        return backbone, feat_dim

    raise ValueError(f"Unknown backbone_name: {backbone_name}")


@torch.no_grad()
def get_feature_hw(backbone_name: str, device: str, input_size: int, wrapper_cls):
    tmp = wrapper_cls(backbone_name, num_classes=2, use_energy=False).to(device)
    tmp.eval()
    x = torch.zeros(1, 3, input_size, input_size, device=device)
    feat = tmp.forward_features_pre_mask(x)
    Hf, Wf = feat.shape[-2], feat.shape[-1]
    del tmp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return Hf, Wf
