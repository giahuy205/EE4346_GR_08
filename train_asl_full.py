"""Train a full 26-letter (A-Z) ASL model with Fine-tuning Partial for webcam_asl_demo.py."""

import argparse
from pathlib import Path

import torch

from src.config import TrainConfig
from src.datasets import prepare_asl_dataloaders, set_seed
from src.engine import train_and_evaluate
from src.models import VALID_ARCHS, build_model, build_optimizer, describe_model_strategy


ASL_FULL_CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train full 26-class (A-Z) ASL Fine-tuning Partial model")
    parser.add_argument("--arch", choices=list(VALID_ARCHS), default="resnet50")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_per_class", type=int, default=300)
    parser.add_argument("--data_dir", default="./data/asl_full")
    parser.add_argument("--output_dir", default="./outputs")
    args = parser.parse_args()

    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, asl_max_per_class=args.max_per_class)
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, class_names = prepare_asl_dataloaders(
        data_dir=args.data_dir,
        fraction=1.0,
        max_per_class=cfg.asl_max_per_class,
        img_size=cfg.img_size,
        batch_size=cfg.batch_size,
        num_workers=2 if device.type == "cuda" else 0,
        seed=cfg.seed,
        selected_classes=ASL_FULL_CLASSES,
    )

    mode = "fine_tuning_partial"
    model = build_model(arch=args.arch, num_classes=len(class_names), mode=mode)
    describe_model_strategy(model, arch=args.arch, mode=mode, lr_head=cfg.lr_head, lr_backbone=cfg.lr_backbone)

    optimizer = build_optimizer(
        model,
        arch=args.arch,
        mode=mode,
        lr_head=cfg.lr_head,
        lr_backbone=cfg.lr_backbone,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    ckpt_path = Path(args.output_dir) / "checkpoints" / f"asl_full_{args.arch}_{mode}.pth"
    result = train_and_evaluate(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        epochs=cfg.epochs,
        save_path=str(ckpt_path),
        class_names=class_names,
        arch=args.arch,
        mode=mode,
        use_amp=cfg.use_amp,
    )
    print(
        f"\nDone! Test Acc: {result['test_acc']:.4f} | Macro-F1: {result['test_macro_f1']:.4f}\n"
        f"Run webcam demo with:\n"
        f"  python webcam_asl_demo.py --ckpt {ckpt_path}"
    )


if __name__ == "__main__":
    main()
