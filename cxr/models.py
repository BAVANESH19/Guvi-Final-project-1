"""The three classifiers. Each returns 14 raw logits (apply sigmoid for probabilities).

Every model exposes `model.gradcam_layer`: the last convolutional block, used by Grad-CAM.
"""
import torch
import torch.nn as nn
from torchvision import models as tvm


class ResNet18Classifier(nn.Module):
    """ImageNet ResNet-18 with a new 14-output head (transfer learning)."""

    def __init__(self, n_classes, pretrained=True, dropout=0.2):
        super().__init__()
        w = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = tvm.resnet18(weights=w)
        in_f = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, n_classes))
        self.gradcam_layer = self.backbone.layer4

    def forward(self, x):
        return self.backbone(x)


class VGG19Classifier(nn.Module):
    """ImageNet VGG-19 (with batch norm) conv features + global average pooling + linear head.

    The original VGG head (25088 -> 4096 -> 4096) has ~120M parameters, overfits and is
    slow; replacing it with GAP + one linear layer is the usual choice for CXR work and
    makes Grad-CAM cleaner.
    """

    def __init__(self, n_classes, pretrained=True, dropout=0.3):
        super().__init__()
        w = tvm.VGG19_BN_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = tvm.vgg19_bn(weights=w)
        self.features = vgg.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(512, n_classes))
        # last ReLU before the final max-pool -> 14x14 maps at 224 input
        self.gradcam_layer = self.features[-2]

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class SEBlock(nn.Module):
    """Squeeze-and-excitation: lets the net re-weight channels (cheap, helps from-scratch CNNs)."""

    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, c // r),
                                nn.ReLU(inplace=True), nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)[:, :, None, None]


class CustomCNN(nn.Module):
    """From-scratch baseline: 5 stages of (conv-BN-ReLU)x2 + SE + max-pool, ~3.5M params.

    224 -> 112 -> 56 -> 28 -> 14 -> 7 spatial size; global average pooling; linear head.
    """

    def __init__(self, n_classes, pretrained=False, dropout=0.3, widths=(32, 64, 128, 256, 384)):
        super().__init__()
        stem = nn.Sequential(nn.Conv2d(3, widths[0], 7, stride=2, padding=3, bias=False),
                             nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))  # 112
        stages, c = [], widths[0]
        for i, w in enumerate(widths):
            stages.append(nn.Sequential(conv_block(c, w), SEBlock(w)))
            if i < len(widths) - 1:
                stages.append(nn.MaxPool2d(2))
            c = w
        self.features = nn.Sequential(stem, *stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, n_classes))
        self.gradcam_layer = self.features[-1]
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


REGISTRY = {"resnet18": ResNet18Classifier, "vgg19": VGG19Classifier, "custom_cnn": CustomCNN}


def build_model(name, cfg):
    mc = cfg["models"][name]
    return REGISTRY[name](len(cfg["labels"]), pretrained=mc["pretrained"], dropout=mc["dropout"])


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(path, cfg, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    name = ckpt["model_name"]
    cfg2 = {**cfg, "models": {**cfg["models"], name: {**cfg["models"][name], "pretrained": False}}}
    model = build_model(name, cfg2)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
