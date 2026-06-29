"""Loss functions for medical image segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice loss for binary or multi-class segmentation."""

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class WeightedBCELoss(nn.Module):
    """Weighted binary cross-entropy for class imbalance."""

    def __init__(self, w_pos=1.0, w_neg=0.02):
        super().__init__()
        self.w_pos = w_pos
        self.w_neg = w_neg

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        loss_pos = -self.w_pos * target * torch.log(pred + 1e-7)
        loss_neg = -self.w_neg * (1 - target) * torch.log(1 - pred + 1e-7)
        return (loss_pos + loss_neg).mean()


class CombinedLoss(nn.Module):
    """Weighted BCE + Dice loss (Eq. 13-15)."""

    def __init__(self, w_pos=1.0, w_neg=0.02, smooth=1e-6):
        super().__init__()
        self.bce = WeightedBCELoss(w_pos, w_neg)
        self.dice = DiceLoss(smooth)

    def forward(self, pred, target):
        return self.bce(pred, target) + self.dice(pred, target)


class MultiClassDiceLoss(nn.Module):
    """Multi-class Dice loss (Eq. 16)."""

    def __init__(self, num_classes, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, pred, target):
        # pred: (B, C, H, W), target: (B, H, W) with class indices
        pred = F.softmax(pred, dim=1)
        total_loss = 0.0
        for c in range(1, self.num_classes + 1):  # exclude background
            pred_c = pred[:, c, :, :]
            target_c = (target == c).float()
            intersection = (pred_c * target_c).sum(dim=(1, 2))
            union = pred_c.sum(dim=(1, 2)) + target_c.sum(dim=(1, 2))
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            total_loss += (1.0 - dice.mean())
        return total_loss / self.num_classes
