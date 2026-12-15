"""Export 4-panel visual comparison images (Original | Scratch | Feature Extraction | Fine-tuning + Grad-CAM)."""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD, TrainConfig
from src.datasets import prepare_asl_dataloaders, prepare_pet_dataloaders
from src.gradcam import GradCAM, overlay_gradcam
from src.models import build_model, get_target_conv_layer


EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def _load_ckpt(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    arch = ckpt["arch"]
    class_names = ckpt["class_names"]
    model = build_model(arch=arch, num_classes=len(class_names), mode="fine_tuning_full")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, arch, class_names


def _predict_single(model: torch.nn.Module, arch: str, img_tensor: torch.Tensor, orig_img: Image.Image) -> Tuple[int, float, Image.Image]:
    with torch.no_grad():
        logits = model(img_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)
        conf, pred_idx = probs.max(dim=0)

    cam = GradCAM(model, get_target_conv_layer(model, arch))
    try:
        heatmap = cam.generate(img_tensor, class_idx=int(pred_idx.item()))
    finally:
        cam.remove_hooks()

    cam_overlay = overlay_gradcam(orig_img, heatmap)
    return int(pred_idx.item()), float(conf.item()), cam_overlay


def export_for_dataset(
    dataset_name: str,
    arch: str,
    fraction: float,
    data_dir: str,
    output_dir: str,
    num_samples: int = 3,
) -> List[str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = TrainConfig()

    if dataset_name == "pet":
        _, _, test_loader, class_names = prepare_pet_dataloaders(
            data_dir=data_dir,
            fraction=fraction,
            img_size=cfg.img_size,
            batch_size=cfg.batch_size,
            num_workers=0,
            seed=cfg.seed,
            selected_breeds=cfg.pet_breeds,
        )
    else:
        _, _, test_loader, class_names = prepare_asl_dataloaders(
            data_dir=data_dir,
            fraction=fraction,
            max_per_class=cfg.asl_max_per_class,
            img_size=cfg.img_size,
            batch_size=cfg.batch_size,
            num_workers=0,
            seed=cfg.seed,
            selected_classes=cfg.asl_classes,
        )

    frac_tag = f"{int(fraction * 100)}pct"
    ckpt_dir = Path(output_dir) / "checkpoints"
    modes = ["scratch", "feature_extraction", "fine_tuning_full"]
    models_map: Dict[str, Tuple[torch.nn.Module, str]] = {}

    for mode in modes:
        ckpt_path = ckpt_dir / f"{dataset_name}_{arch}_{mode}_{frac_tag}.pth"
        if not ckpt_path.exists():
            print(f"[Skip] Missing checkpoint: {ckpt_path}")
            return []
        m, loaded_arch, _ = _load_ckpt(ckpt_path, device)
        models_map[mode] = (m, loaded_arch)

    test_samples = test_loader.dataset.samples[:250]
    contrast_cases = []  # FT right, FE wrong
    scratch_fail_cases = []  # FT & FE right, Scratch wrong
    agree_cases = []  # All or FT & FE right

    for img_path, true_idx in test_samples:
        orig_img = Image.open(img_path).convert("RGB")
        inp = EVAL_TRANSFORM(orig_img).unsqueeze(0).to(device)

        preds = {}
        with torch.no_grad():
            for mode, (m, _) in models_map.items():
                p = int(m(inp).argmax(dim=1).item())
                preds[mode] = p

        ft_ok = preds["fine_tuning_full"] == true_idx
        fe_ok = preds["feature_extraction"] == true_idx
        sc_ok = preds["scratch"] == true_idx

        if ft_ok and not fe_ok:
            contrast_cases.append((img_path, true_idx))
        elif ft_ok and fe_ok and not sc_ok:
            scratch_fail_cases.append((img_path, true_idx))
        elif ft_ok and fe_ok:
            agree_cases.append((img_path, true_idx))

    chosen = (contrast_cases[:2] + scratch_fail_cases[:1] + agree_cases[:2])[:num_samples]
    if not chosen:
        chosen = test_samples[:num_samples]

    plots_dir = Path(output_dir) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[str] = []

    mode_titles = {
        "scratch": "Train from Scratch",
        "feature_extraction": "Feature Extraction",
        "fine_tuning_full": "Fine-tuning (Full)",
    }

    for idx, (img_path, true_idx) in enumerate(chosen, start=1):
        orig_img = Image.open(img_path).convert("RGB")
        inp = EVAL_TRANSFORM(orig_img).unsqueeze(0).to(device)

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
        axes[0].imshow(orig_img)
        axes[0].set_title(f"Ảnh gốc\nNhãn thật: {class_names[true_idx]}", fontsize=11, fontweight="bold", pad=10)
        axes[0].axis("off")

        for ax, mode in zip(axes[1:], modes):
            m, loaded_arch = models_map[mode]
            pred_idx, conf, cam_img = _predict_single(m, loaded_arch, inp, orig_img)
            is_correct = pred_idx == true_idx
            color = "green" if is_correct else "red"
            mark = "✓" if is_correct else "✗"

            ax.imshow(cam_img)
            ax.set_title(
                f"{mode_titles[mode]}\n{mark} {class_names[pred_idx]} ({conf * 100:.1f}%)",
                fontsize=11,
                color=color,
                fontweight="bold",
                pad=10,
            )
            ax.axis("off")

        plt.tight_layout()
        out_path = plots_dir / f"{dataset_name}_{arch}_visual_sample_{idx}.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0.25, facecolor="white")
        plt.close(fig)
        saved_paths.append(str(out_path))
        print(f"Saved visual comparison: {out_path}")

    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 4-panel prediction + Grad-CAM comparisons")
    parser.add_argument("--dataset", choices=["pet", "asl", "all"], default="all")
    parser.add_argument("--arch", default="resnet50")
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--num_samples", type=int, default=3)
    args = parser.parse_args()

    datasets_to_run = ["pet", "asl"] if args.dataset == "all" else [args.dataset]
    for ds in datasets_to_run:
        ds_dir = str(Path(args.data_dir) / ds)
        export_for_dataset(
            dataset_name=ds,
            arch=args.arch,
            fraction=args.fraction,
            data_dir=ds_dir,
            output_dir=args.output_dir,
            num_samples=args.num_samples,
        )


if __name__ == "__main__":
    main()
