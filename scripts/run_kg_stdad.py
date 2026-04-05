from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from kg_stdad.config import KGSTDADConfig
from kg_stdad.data.datasets import load_csv_dataset, load_excel_dataset, load_smd_dataset
from kg_stdad.pipeline import run_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="Run KG-STDAD")
    parser.add_argument("--dataset", choices=["swat", "smd", "wcd", "custom"], required=True)
    parser.add_argument("--file_path", type=str, default="")
    parser.add_argument("--train_path", type=str, default="")
    parser.add_argument("--test_path", type=str, default="")
    parser.add_argument("--label_path", type=str, default="")
    parser.add_argument("--train_row_start", type=int, default=0)
    parser.add_argument("--train_row_end", type=int, default=0)
    parser.add_argument("--test_row_start", type=int, default=0)
    parser.add_argument("--feature_col_start", type=int, default=0)
    parser.add_argument("--feature_col_end", type=int, default=None)
    parser.add_argument("--label_col", type=int, default=-1)
    parser.add_argument("--train_ratio", type=float, default=0.67)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seq_len", type=int, default=100)
    parser.add_argument("--stride", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=6)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--beta_kl", type=float, default=1.0)
    parser.add_argument("--gmm_components", type=int, default=3)
    parser.add_argument("--depth_lambda", type=float, default=0.8)
    parser.add_argument("--depth_alpha", type=float, default=1.0)
    parser.add_argument("--depth_tau", type=float, default=0.05)
    parser.add_argument("--disable_temporal", action="store_true")
    parser.add_argument("--disable_spatial", action="store_true")
    parser.add_argument("--disable_kg", action="store_true")
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dataset == "smd":
        bundle = load_smd_dataset(args.train_path, args.test_path, args.label_path)
    elif args.dataset in {"swat", "custom"}:
        bundle = load_excel_dataset(
            file_path=args.file_path,
            train_row_start=args.train_row_start,
            train_row_end=args.train_row_end,
            test_row_start=args.test_row_start,
            feature_col_start=args.feature_col_start,
            feature_col_end=args.feature_col_end,
            label_col=args.label_col,
        )
    else:
        bundle = load_csv_dataset(
            file_path=args.file_path,
            feature_col_start=args.feature_col_start,
            feature_col_end=args.feature_col_end,
            label_col=args.label_col,
            train_ratio=args.train_ratio,
        )

    cfg = KGSTDADConfig(
        dataset=args.dataset,
        seed=args.seed,
        device=args.device,
        seq_len=args.seq_len,
        stride=args.stride,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
        latent_dim=args.latent_dim,
        beta_kl=args.beta_kl,
        gmm_components=args.gmm_components,
        depth_lambda=args.depth_lambda,
        depth_alpha=args.depth_alpha,
        depth_tau=args.depth_tau,
        enable_temporal=not args.disable_temporal,
        enable_spatial=not args.disable_spatial,
        enable_kg=not args.disable_kg,
        output_dir=args.output_dir,
    )
    results = run_experiment(bundle, cfg)
    print(results["test_metrics"])


if __name__ == "__main__":
    main()
