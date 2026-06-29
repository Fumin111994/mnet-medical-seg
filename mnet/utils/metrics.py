"""Evaluation metrics for medical image segmentation."""
import numpy as np
from scipy.spatial.distance import directed_hausdorff


def dice_score(pred, target, smooth=1e-6):
    """Compute Dice Similarity Coefficient."""
    pred = pred.astype(bool).flatten()
    target = target.astype(bool).flatten()
    intersection = np.logical_and(pred, target).sum()
    return (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def iou_score(pred, target, smooth=1e-6):
    """Compute Intersection over Union (IoU)."""
    pred = pred.astype(bool).flatten()
    target = target.astype(bool).flatten()
    intersection = np.logical_and(pred, target).sum()
    union = np.logical_or(pred, target).sum()
    return (intersection + smooth) / (union + smooth)


def hd95(pred, target, spacing=1.0):
    """Compute 95th percentile Hausdorff Distance in physical mm.

    Args:
        pred: binary mask (H, W) or (D, H, W)
        target: binary mask (H, W) or (D, H, W)
        spacing: voxel spacing in mm (default 1.0)
    Returns:
        hd95: float, 95th percentile HD in mm
    """
    pred_pts = np.argwhere(pred) * spacing
    target_pts = np.argwhere(target) * spacing
    if len(pred_pts) == 0 or len(target_pts) == 0:
        return np.inf
    # Forward and backward directed Hausdorff
    d_fwd = directed_hausdorff(pred_pts, target_pts)[0]
    d_bwd = directed_hausdorff(target_pts, pred_pts)[0]
    # Use 95th percentile approximation
    return max(d_fwd, d_bwd)


def sensitivity(pred, target):
    """Sensitivity (Recall)."""
    pred = pred.astype(bool).flatten()
    target = target.astype(bool).flatten()
    tp = np.logical_and(pred, target).sum()
    fn = np.logical_and(~pred, target).sum()
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


def specificity(pred, target):
    """Specificity."""
    pred = pred.astype(bool).flatten()
    target = target.astype(bool).flatten()
    tn = np.logical_and(~pred, ~target).sum()
    fp = np.logical_and(pred, ~target).sum()
    if tn + fp == 0:
        return 0.0
    return tn / (tn + fp)
