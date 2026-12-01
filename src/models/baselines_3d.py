"""
Comparison models for the reviewer-requested baselines, plus a single builder
used by the CV runner. All models take 1 x 32^3 inputs and return 2 logits.

  resnet18_3d : MONAI ResNet-18 (3D). Stem changed the same way as the DenseNet
                (3x3x3 stride-1 conv, no max-pool) so 32^3 inputs are not
                collapsed before the first residual stage.
  vit_3d      : small 3D Vision Transformer (MONAI ViT), 4^3 patches -> 512
                tokens, 6 layers, width 192, 3 heads. Kept small on purpose:
                a few hundred patients cannot support a large transformer.
"""
import torch.nn as nn
from monai.networks.nets import ViT, resnet18

from src.models.densenet_3d import build_densenet


def _count(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def build_resnet18_3d(cfg: dict) -> nn.Module:
    m = cfg.get("model", {})
    model = resnet18(
        spatial_dims=3,
        n_input_channels=m.get("in_channels", 1),
        num_classes=m.get("out_channels", 2),
        conv1_t_size=3,
        conv1_t_stride=1,
        no_max_pool=True,
        pretrained=False,
    )
    print(f"[model] ResNet-18-3D (modified stem) | {_count(model):.2f}M parameters")
    return model


class _ViTLogits(nn.Module):
    """MONAI ViT returns (logits, hidden_states); keep the logits only."""

    def __init__(self, vit: nn.Module):
        super().__init__()
        self.vit = vit

    def forward(self, x):
        return self.vit(x)[0]


def build_vit_3d(cfg: dict) -> nn.Module:
    m = cfg.get("model", {})
    vit = ViT(
        in_channels=m.get("in_channels", 1),
        img_size=tuple(cfg["data"]["input_shape"][1:]),
        patch_size=m.get("patch_size", 4),
        hidden_size=m.get("hidden_size", 192),
        mlp_dim=m.get("mlp_dim", 768),
        num_layers=m.get("num_layers", 6),
        num_heads=m.get("num_heads", 3),
        proj_type="conv",
        pos_embed_type="learnable",
        classification=True,
        num_classes=m.get("out_channels", 2),
        dropout_rate=m.get("dropout", 0.1),
        spatial_dims=3,
        post_activation=None,   # plain linear logits (MONAI default applies Tanh)
        qkv_bias=True,
    )
    model = _ViTLogits(vit)
    print(f"[model] ViT-3D small | {_count(model):.2f}M parameters")
    return model


def build_model(cfg: dict) -> nn.Module:
    name = cfg.get("model", {}).get("name", "densenet121_3d")
    if name == "densenet121_3d":
        return build_densenet(cfg)
    if name == "resnet18_3d":
        return build_resnet18_3d(cfg)
    if name == "vit_3d":
        return build_vit_3d(cfg)
    raise ValueError(f"unknown model.name {name!r}")
