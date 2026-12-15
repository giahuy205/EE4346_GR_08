"""CLI runner for single experiments or the full Transfer Learning comparison matrix."""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch

from src.config import TrainConfig
from src.datasets import prepare_asl_dataloaders, prepare_pet_dataloaders, set_seed
from src.engine import train_and_evaluate
from src.models import VALID_ARCHS, VALID_MODES, build_model, build_optimizer, count_parameters, describe_model_strategy
from src.visualize import plot_comparison_summary, plot_confusion_matrix, plot_cost_vs_accuracy, plot_learning_curves


def run_single(
    dataset_name: str,
    arch: str,
    mode: str,
    fraction: float,
    cfg: TrainConfig,
    data_dir: str,
    output_dir: str,
) -> Dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dataset_name == "pet":
        train_loader, val_loader, test_loader, class_names = prepare_pet_dataloaders(
            data_dir=data_dir,
            fraction=fraction,
            img_size=cfg.img_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            seed=cfg.seed,
            selected_breeds=cfg.pet_breeds,
        )
    elif dataset_name == "asl":
        train_loader, val_loader, test_loader, class_names = prepare_asl_dataloaders(
            data_dir=data_dir,
            fraction=fraction,
            max_per_class=cfg.asl_max_per_class,
            img_size=cfg.img_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            seed=cfg.seed,
            selected_classes=cfg.asl_classes,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    model = build_model(arch=arch, num_classes=len(class_names), mode=mode)
    total_params, trainable_params = count_parameters(model)

    optimizer = build_optimizer(
        model,
        arch=arch,
        mode=mode,
        lr_head=cfg.lr_head,
        lr_backbone=cfg.lr_backbone,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    frac_tag = f"{int(fraction * 100)}pct"
    run_name = f"{dataset_name}_{arch}_{mode}_{frac_tag}"
    ckpt_path = Path(output_dir) / "checkpoints" / f"{run_name}.pth"

    print(f"\n=== Running {run_name} on {device} ===")
    describe_model_strategy(model, arch=arch, mode=mode, lr_head=cfg.lr_head, lr_backbone=cfg.lr_backbone)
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
        arch=arch,
        mode=mode,
        use_amp=cfg.use_amp,
    )

    cm_path = Path(output_dir) / "plots" / f"{run_name}_cm.png"
    plot_confusion_matrix(
        result["confusion_matrix"],
        class_names=class_names,
        title=f"Confusion Matrix: {run_name}",
        save_path=str(cm_path),
    )

    print(
        f"Done {run_name} | Test Acc: {result['test_acc']:.4f} | "
        f"Macro-F1: {result['test_macro_f1']:.4f} | "
        f"Time: {result['train_time_sec']:.1f}s ({result['time_per_epoch_sec']:.2f}s/ep) | "
        f"Peak VRAM: {result['peak_vram_mb']:.1f} MB"
    )

    frozen_params = total_params - trainable_params
    trainable_pct = round((trainable_params / total_params) * 100.0, 2) if total_params > 0 else 0.0

    return {
        "dataset": dataset_name,
        "arch": arch,
        "mode": mode,
        "fraction": fraction,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "trainable_pct": trainable_pct,
        "best_val_acc": round(result["best_val_acc"], 4),
        "test_acc": round(result["test_acc"], 4),
        "test_macro_f1": round(result["test_macro_f1"], 4),
        "train_time_sec": round(result["train_time_sec"], 2),
        "time_per_epoch_sec": round(result["time_per_epoch_sec"], 2),
        "peak_vram_mb": round(result["peak_vram_mb"], 1),
        "checkpoint_path": result["checkpoint_path"],
        "history": result["history"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EE4346: Feature Extraction vs Fine-tuning Runner")
    parser.add_argument("--dataset", choices=["pet", "asl"], default="pet")
    parser.add_argument("--arch", choices=list(VALID_ARCHS), default="resnet50")
    parser.add_argument("--mode", choices=list(VALID_MODES), default="feature_extraction")
    parser.add_argument("--fraction", type=float, default=1.0, help="Train data fraction (e.g. 0.1 or 1.0)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--run_all", action="store_true", help="Run full comparison matrix across datasets and modes")
    args = parser.parse_args()

    cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.run_all:
        res = run_single(
            dataset_name=args.dataset,
            arch=args.arch,
            mode=args.mode,
            fraction=args.fraction,
            cfg=cfg,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
        )
        hist_path = out_dir / "plots" / f"{args.dataset}_{args.arch}_{args.mode}_{int(args.fraction*100)}pct_curves.png"
        plot_learning_curves({args.mode: res["history"]}, title=f"{args.dataset.upper()} ({args.arch})", save_path=str(hist_path))
        return

    summary_rows: List[Dict] = []
    modes_to_run = ["scratch", "feature_extraction", "fine_tuning_partial", "fine_tuning_full"]

    csv_path = out_dir / "results_summary.csv"
    if csv_path.exists():
        existing_df = pd.read_csv(csv_path)
        summary_rows = existing_df[existing_df["arch"] != args.arch].to_dict(orient="records")

    for ds in ["pet", "asl"]:
        ds_data_dir = str(Path(args.data_dir) / ds)
        for frac in [0.1, 1.0]:
            histories = {}
            for mode in modes_to_run:
                res = run_single(
                    dataset_name=ds,
                    arch=args.arch,
                    mode=mode,
                    fraction=frac,
                    cfg=cfg,
                    data_dir=ds_data_dir,
                    output_dir=args.output_dir,
                )
                histories[mode] = res.pop("history")
                summary_rows.append(res)
                # Save incrementally after each run to prevent data loss on Colab disconnect
                pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

            curve_path = out_dir / "plots" / f"{ds}_{args.arch}_{int(frac*100)}pct_comparison.png"
            plot_learning_curves(
                histories,
                title=f"{ds.upper()} - {args.arch} ({int(frac*100)}% Train Data)",
                save_path=str(curve_path),
            )

    plot_comparison_summary(str(csv_path), str(out_dir / "plots" / "overall_comparison.png"))
    plot_cost_vs_accuracy(str(csv_path), str(out_dir / "plots" / "cost_vs_accuracy.png"))
    with open(out_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"\nSaved full summary to {csv_path}")


if __name__ == "__main__":
    main()
