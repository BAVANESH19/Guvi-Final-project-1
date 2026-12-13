"""Losses for imbalanced multi-label learning.

Why: Hernia is ~0.2% of images and Infiltration ~18%. Plain BCE lets the model
predict "absent" for rare labels and still get low loss. Two fixes:
  * weighted BCE: multiply the positive term of label k by pos_weight_k = (neg_k/pos_k)^power
  * focal loss: down-weight easy examples so hard (often rare-positive) ones dominate
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pos_weight(train_targets, power=0.5, max_weight=50.0):
    """train_targets: (N, 14) numpy array of 0/1."""
    pos = train_targets.sum(0).clip(min=1)
    neg = len(train_targets) - pos
    w = (neg / pos) ** power
    return torch.tensor(w, dtype=torch.float32).clamp(max=max_weight)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none",
                                                 pos_weight=self.pos_weight)
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        return ((1 - p_t) ** self.gamma * bce).mean()


def build_loss(cfg, train_targets):
    t = cfg["train"]
    if t["loss"] == "bce":
        return nn.BCEWithLogitsLoss()
    pw = compute_pos_weight(train_targets, t["pos_weight_power"])
    if t["loss"] == "weighted_bce":
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if t["loss"] == "focal":
        return FocalLoss(t["focal_gamma"], pos_weight=pw)
    raise ValueError(t["loss"])
