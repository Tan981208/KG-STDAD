from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_scores(scores: np.ndarray, labels: np.ndarray | None, out_path: str | Path, title: str, threshold: float | None = None) -> None:
    xs = np.arange(len(scores))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, scores, color="#355070", label="score")
    if threshold is not None:
        plt.axhline(threshold, color="#d62828", linestyle="--", label=f"thr={threshold:.4f}")
    if labels is not None and len(labels) == len(scores):
        mask = labels > 0
        if mask.any():
            padded = np.pad(mask.astype(int), (1, 1))
            edges = np.diff(padded)
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]
            for idx, (s, e) in enumerate(zip(starts, ends)):
                plt.axvspan(s, e, color="#f77f00", alpha=0.18, label="label=1" if idx == 0 else None)
    plt.title(title)
    plt.xlabel("Time Step")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150)
    plt.close()


def plot_attention(attn: np.ndarray, out_path: str | Path, title: str) -> None:
    plt.figure(figsize=(8, 6), dpi=160)
    plt.imshow(attn, aspect="auto", cmap="magma")
    plt.colorbar(fraction=0.03, pad=0.02)
    plt.title(title)
    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=160)
    plt.close()
