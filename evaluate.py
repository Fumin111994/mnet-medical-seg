"""Evaluation script for M-Net.

Usage:
    python evaluate.py --config configs/lits_baseline.yaml \
                       --checkpoint checkpoints/mnet_lits_mag_seed42/best_model.pth \
                       --test_dir data/LiTS/test \
                       --output_dir results/predictions
"""
import argparse
import os
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from mnet.models import MNet, MNetConcat
from mnet.utils import dice_score, iou_score, hd95, sensitivity, specificity


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate M-Net")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--test_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results/predictions")
    parser.add_argument("--save_predictions", action="store_true")
    return parser.parse_args()


def load_model(checkpoint_path, config, device):
    """Load model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    variant = ckpt.get("variant", "mag")

    if variant == "mag":
        model = MNet(
            in_ch=config["model"]["in_channels"],
            out_ch=config["model"]["num_classes"],
            base_ch=config["model"]["base_channels"],
            use_mag=True,
        )
    elif variant == "concat":
        model = MNetConcat(
            in_ch=config["model"]["in_channels"],
            out_ch=config["model"]["num_classes"],
            base_ch=config["model"]["base_channels"],
        )
    else:
        from mnet.models import UNet
        model = UNet(
            in_ch=config["model"]["in_channels"],
            out_ch=config["model"]["num_classes"],
            base_ch=config["model"]["base_channels"],
        )

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Load model
    model = load_model(args.checkpoint, config, device)
    print(f"Loaded model from {args.checkpoint}")

    # Transforms
    img_size = config["data"]["img_size"]
    img_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    mask_transform = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST),
        transforms.ToTensor(),
    ])

    # Output directory
    if args.save_predictions:
        os.makedirs(args.output_dir, exist_ok=True)

    # Evaluate
    all_dice, all_iou, all_hd95, all_sen, all_spe = [], [], [], [], []

    import glob
    img_paths = sorted(glob.glob(os.path.join(args.test_dir, "images", "*.png")))
    mask_paths = sorted(glob.glob(os.path.join(args.test_dir, "masks", "*.png")))

    with torch.no_grad():
        for img_path, mask_path in tqdm(zip(img_paths, mask_paths), total=len(img_paths)):
            img = Image.open(img_path).convert('L')
            mask = Image.open(mask_path).convert('L')

            img_t = img_transform(img).unsqueeze(0).to(device)
            mask_t = mask_transform(mask).squeeze().numpy()

            output = model(img_t)
            if isinstance(output, tuple):
                output = output[0]
            pred = (torch.sigmoid(output) > 0.5).squeeze().cpu().numpy().astype(np.uint8)

            # Compute metrics
            all_dice.append(dice_score(pred, mask_t))
            all_iou.append(iou_score(pred, mask_t))
            all_hd95.append(hd95(pred, mask_t))
            all_sen.append(sensitivity(pred, mask_t))
            all_spe.append(specificity(pred, mask_t))

            if args.save_predictions:
                pred_img = Image.fromarray((pred * 255).astype(np.uint8))
                pred_img.save(os.path.join(args.output_dir, os.path.basename(img_path)))

    # Report results
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"DSC:        {np.mean(all_dice):.4f} +/- {np.std(all_dice):.4f}")
    print(f"IoU:        {np.mean(all_iou):.4f} +/- {np.std(all_iou):.4f}")
    print(f"HD95:       {np.mean(all_hd95):.2f} +/- {np.std(all_hd95):.2f}")
    print(f"Sensitivity:{np.mean(all_sen):.4f} +/- {np.std(all_sen):.4f}")
    print(f"Specificity:{np.mean(all_spe):.4f} +/- {np.std(all_spe):.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
