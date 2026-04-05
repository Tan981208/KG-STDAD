from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class KGSTDADConfig:
    dataset: str = "swat"
    seed: int = 42
    device: str = "auto"
    seq_len: int = 100
    stride: int = 20
    batch_size: int = 32
    epochs: int = 30
    lr: float = 1e-4
    d_model: int = 128
    nhead: int = 6
    num_layers: int = 4
    dropout: float = 0.1
    latent_dim: int = 64
    beta_kl: float = 1.0
    spatial_pred_len: int = 1
    depth_lambda: float = 0.8
    depth_alpha: float = 1.0
    depth_tau: float = 0.05
    edge_dim: int = 3
    gmm_components: int = 3
    output_dir: str = "work_dirs/default"
    enable_temporal: bool = True
    enable_spatial: bool = True
    enable_kg: bool = True

    def to_dict(self) -> dict:
        return asdict(self)
