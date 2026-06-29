"""Training script for M-Net.

Usage:
    # Train M-Net on LiTS dataset
    python train.py --config configs/lits_baseline.yaml --seed 42

    # Train with specific variant
    python train.py --config configs/lits_baseline.yaml --variant mag --seed 42

    # Ablation: no MAG (simple concatenation)
    python train.py --config configs/lits_baseline.yaml --variant concat --seed 42
"""
import argparse
import os
import random
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from mnet.models import MNet, MNetConcat
from mnet.data import get_dataloader
from mnet.utils import CombinedLoss, dice_score, iou_score, hd95, sensitivity, specificity


def set_seed(seed):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description="Train M-Net")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    parser.add_argument("--variant", type=str, default="mag",
                        choices=["mag", "concat", "unet"],
                        help="Model variant: mag (full M-Net), concat (no MAG), unet (baseline)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    return parser.parse_args()


def build_model(config, variant):
    """Build model based on variant."""
    in_ch = config.get("in_channels", 1)
    out_ch = config.get("num_classes", 1)
    base_ch = config.get("base_channels", 64)

    if variant == "mag":
        model = MNet(in_ch=in_ch, out_ch=out_ch, base_ch=base_ch, use_mag=True)
    elif variant == "concat":
        model = MNetConcat(in_ch=in_ch, out_ch=out_ch, base_ch=base_ch)
    else:  # unet
        from mnet.models import UNet
        model = UNet(in_ch=in_ch, out_ch=out_ch, base_ch=base_ch)

    return model


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for imgs, masks, _ in tqdm(loader, desc="Training"):
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_dice, all_iou, all_hd95, all_sen, all_spe = [], [], [], [], []

    with torch.no_grad():
        for imgs, masks, _ in tqdm(loader, desc="Validation"):
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            loss = criterion(outputs, masks)
            total_loss += loss.item()

            # Compute metrics
            preds = (torch.sigmoid(outputs) > 0.5).cpu().numpy()
            masks_np = masks.cpu().numpy()
            for pred, mask in zip(preds, masks_np):
                pred_bin = pred[0].astype(np.uint8)
                mask_bin = mask[0].astype(np.uint8)
                all_dice.append(dice_score(pred_bin, mask_bin))
                all_iou.append(iou_score(pred_bin, mask_bin))
                all_hd95.append(hd95(pred_bin, mask_bin))
                all_sen.append(sensitivity(pred_bin, mask_bin))
                all_spe.append(specificity(pred_bin, mask_bin))

    metrics = {
        "loss": total_loss / len(loader),
        "dice": np.mean(all_dice),
        "iou": np.mean(all_iou),
        "hd95": np.mean(all_hd95),
        "sensitivity": np.mean(all_sen),
        "specificity": np.mean(all_spe),
    }
    return metrics


def main():
    args = parse_args()
    set_seed(args.seed)

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    train_loader = get_dataloader(
        config["data"]["train_dir"],
        batch_size=config["training"]["batch_size"],
        img_size=config["data"]["img_size"],
        augment=True,
        use_weighted_sampler=config["data"].get("use_weighted_sampler", False),
    )
    val_loader = get_dataloader(
        config["data"]["val_dir"],
        batch_size=config["training"]["batch_size"],
        img_size=config["data"]["img_size"],
        augment=False,
    )

    # Model
    model = build_model(config["model"], args.variant).to(device)
    print(f"Model: {args.variant} | Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Loss and optimizer
    criterion = CombinedLoss(
        w_pos=config["training"].get("w_pos", 1.0),
        w_neg=config["training"].get("w_neg", 0.02),
    )
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=config["training"]["scheduler_patience"],
        factor=config["training"]["scheduler_factor"], verbose=True,
    )

    # Logging
    run_name = f"{config['experiment_name']}_{args.variant}_seed{args.seed}"
    log_dir = os.path.join(config["logging"]["log_dir"], run_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    # Checkpoint directory
    ckpt_dir = os.path.join(config["training"]["checkpoint_dir"], run_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Training loop
    best_dice = 0.0
    patience_counter = 0
    max_patience = config["training"]["early_stopping_patience"]

    for epoch in range(1, config["training"]["max_epochs"] + 1):
        print(f"\nEpoch {epoch}/{config['training']['max_epochs']}")
        start_time = time.time()

        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)

        # Scheduler
        scheduler.step(val_metrics["loss"])

        # Logging
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
        writer.add_scalar("Metrics/DSC", val_metrics["dice"], epoch)
        writer.add_scalar("Metrics/IoU", val_metrics["iou"], epoch)
        writer.add_scalar("Metrics/HD95", val_metrics["hd95"], epoch)
        writer.add_scalar("Metrics/Sensitivity", val_metrics["sensitivity"], epoch)
        writer.add_scalar("Metrics/Specificity", val_metrics["specificity"], epoch)

        elapsed = time.time() - start_time
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f}")
        print(f"  DSC: {val_metrics['dice']:.4f} | IoU: {val_metrics['iou']:.4f} | "
              f"HD95: {val_metrics['hd95']:.2f} | Sen: {val_metrics['sensitivity']:.4f} | "
              f"Spe: {val_metrics['specificity']:.4f} | Time: {elapsed:.1f}s")

        # Save best checkpoint
        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            patience_counter = 0
            ckpt_path = os.path.join(ckpt_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_dice": best_dice,
                "config": config,
                "variant": args.variant,
                "seed": args.seed,
            }, ckpt_path)
            print(f"  >> Best model saved (DSC={best_dice:.4f})")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= max_patience:
            print(f"Early stopping at epoch {epoch}")
            break

    writer.close()
    print(f"\nTraining completed. Best validation DSC: {best_dice:.4f}")


if __name__ == "__main__":
    main()
