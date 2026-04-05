from __future__ import annotations

import random
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from kg_stdad.config import KGSTDADConfig
from kg_stdad.data.datasets import (
    DatasetBundle,
    SlidingWindowDataset,
    make_window_labels,
    standardize_bundle,
    window_to_point_scores,
)
from kg_stdad.graph.prior import build_graph_prior
from kg_stdad.models.fusion_gmm import ErrorFusionGMM
from kg_stdad.models.spatial_kg_transformer import KGEnhancedSpatialTransformer
from kg_stdad.models.temporal_transformer_vae import TemporalTransformerVAE
from kg_stdad.utils.io import ensure_dir, save_json, save_numpy
from kg_stdad.utils.metrics import binary_metrics, quantile_threshold
from kg_stdad.utils.plotting import plot_attention, plot_scores


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def _make_loaders(bundle: DatasetBundle, cfg: KGSTDADConfig) -> dict:
    train_recon_ds = SlidingWindowDataset(bundle.train, bundle.train_labels, cfg.seq_len, cfg.stride, predict_next=False)
    test_recon_ds = SlidingWindowDataset(bundle.test, bundle.test_labels, cfg.seq_len, cfg.stride, predict_next=False)
    train_pred_ds = SlidingWindowDataset(bundle.train, bundle.train_labels, cfg.seq_len, cfg.stride, predict_next=True)
    test_pred_ds = SlidingWindowDataset(bundle.test, bundle.test_labels, cfg.seq_len, cfg.stride, predict_next=True)
    return {
        "train_recon": DataLoader(train_recon_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False),
        "test_recon": DataLoader(test_recon_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False),
        "train_pred": DataLoader(train_pred_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False),
        "test_pred": DataLoader(test_pred_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False),
    }


def _collect_temporal_errors(model: TemporalTransformerVAE, loader: DataLoader, device: str) -> np.ndarray:
    errs = []
    model.eval()
    with torch.no_grad():
        for x, _, _ in loader:
            x = x.to(device)
            recon, _, _ = model(x)
            err = (recon - x).pow(2).mean(dim=(1, 2))
            errs.append(err.cpu().numpy())
    return np.concatenate(errs, axis=0) if errs else np.zeros(0, dtype=np.float32)


def _collect_spatial_outputs(
    model: KGEnhancedSpatialTransformer,
    loader: DataLoader,
    device: str,
    community_ids: torch.Tensor,
    depth_mask: torch.Tensor,
    edge_bias: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    errs = []
    last_attn = None
    model.eval()
    with torch.no_grad():
        for x, target, _ in loader:
            x = x.to(device)
            target = target.to(device)
            pred, attn = model(x, community_ids=community_ids, depth_mask=depth_mask, edge_bias=edge_bias)
            err = (pred - target).pow(2).mean(dim=1)
            errs.append(err.cpu().numpy())
            last_attn = attn
    attn_np = np.zeros((depth_mask.size(0), depth_mask.size(1)), dtype=np.float32)
    if last_attn is not None:
        attn_np = last_attn.mean(dim=(0, 1)).cpu().numpy()
    return (np.concatenate(errs, axis=0) if errs else np.zeros(0, dtype=np.float32), attn_np)


def run_experiment(bundle: DatasetBundle, cfg: KGSTDADConfig) -> dict:
    set_seed(cfg.seed)
    bundle = standardize_bundle(bundle)
    device = pick_device(cfg.device)
    output_dir = ensure_dir(cfg.output_dir)
    plot_dir = ensure_dir(output_dir / "plots")
    artifact_dir = ensure_dir(output_dir / "artifacts")

    loaders = _make_loaders(bundle, cfg)
    graph_prior = build_graph_prior(
        bundle.train,
        threshold=0.3,
        alpha=cfg.depth_alpha,
        lambda_decay=cfg.depth_lambda,
        tau=cfg.depth_tau,
    )

    temporal_model = None
    temporal_opt = None
    if cfg.enable_temporal:
        temporal_model = TemporalTransformerVAE(
            input_dim=bundle.train.shape[1],
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_layers=cfg.num_layers,
            latent_dim=cfg.latent_dim,
            dropout=cfg.dropout,
        ).to(device)
        temporal_opt = torch.optim.Adam(temporal_model.parameters(), lr=cfg.lr)

    community_ids = torch.tensor(graph_prior.community_ids, dtype=torch.long, device=device)
    depth_mask = torch.tensor(graph_prior.depth_mask, dtype=torch.float32, device=device)
    edge_bias = torch.tensor(graph_prior.edge_bias, dtype=torch.float32, device=device)
    if not cfg.enable_kg:
        community_ids = torch.zeros_like(community_ids)
        depth_mask = torch.ones_like(depth_mask)
        edge_bias = torch.zeros_like(edge_bias)

    spatial_model = None
    spatial_opt = None
    if cfg.enable_spatial:
        spatial_model = KGEnhancedSpatialTransformer(
            seq_len=cfg.seq_len,
            num_nodes=bundle.train.shape[1],
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_layers=cfg.num_layers,
            num_communities=int(graph_prior.community_ids.max()) + 1 if len(graph_prior.community_ids) else 1,
            edge_dim=edge_bias.shape[-1],
            dropout=cfg.dropout,
        ).to(device)
        spatial_opt = torch.optim.Adam(spatial_model.parameters(), lr=cfg.lr)

    for epoch in range(1, cfg.epochs + 1):
        temp_loss = 0.0
        temp_count = 0
        if cfg.enable_temporal and temporal_model is not None and temporal_opt is not None:
            temporal_model.train()
            for x, target, _ in loaders["train_recon"]:
                x = x.to(device)
                target = target.to(device)
                recon, mu, logvar = temporal_model(x)
                loss, _, _ = temporal_model.loss_function(target, recon, mu, logvar, cfg.beta_kl)
                temporal_opt.zero_grad()
                loss.backward()
                temporal_opt.step()
                temp_loss += loss.item() * x.size(0)
                temp_count += x.size(0)

        spat_loss = 0.0
        spat_count = 0
        if cfg.enable_spatial and spatial_model is not None and spatial_opt is not None:
            spatial_model.train()
            for x, target, _ in loaders["train_pred"]:
                x = x.to(device)
                target = target.to(device)
                pred, _ = spatial_model(x, community_ids=community_ids, depth_mask=depth_mask, edge_bias=edge_bias)
                loss = spatial_model.loss_function(pred, target)
                spatial_opt.zero_grad()
                loss.backward()
                spatial_opt.step()
                spat_loss += loss.item() * x.size(0)
                spat_count += x.size(0)

        print(
            f"Epoch {epoch}/{cfg.epochs} - "
            f"temporal_loss={temp_loss / max(temp_count, 1):.6f} "
            f"spatial_loss={spat_loss / max(spat_count, 1):.6f}"
        )

    if cfg.enable_temporal and temporal_model is not None:
        train_recon_err = _collect_temporal_errors(temporal_model, loaders["train_recon"], device)
        test_recon_err = _collect_temporal_errors(temporal_model, loaders["test_recon"], device)
    else:
        train_recon_err = np.zeros(len(loaders["train_pred"].dataset), dtype=np.float32)
        test_recon_err = np.zeros(len(loaders["test_pred"].dataset), dtype=np.float32)
    if cfg.enable_spatial and spatial_model is not None:
        train_pred_err, train_attn = _collect_spatial_outputs(spatial_model, loaders["train_pred"], device, community_ids, depth_mask, edge_bias)
        test_pred_err, test_attn = _collect_spatial_outputs(spatial_model, loaders["test_pred"], device, community_ids, depth_mask, edge_bias)
    else:
        train_pred_err = np.zeros(len(loaders["train_recon"].dataset), dtype=np.float32)
        test_pred_err = np.zeros(len(loaders["test_recon"].dataset), dtype=np.float32)
        size = len(bundle.feature_names)
        train_attn = np.zeros((size, size), dtype=np.float32)
        test_attn = np.zeros((size, size), dtype=np.float32)

    usable_train = min(len(train_recon_err), len(train_pred_err))
    usable_test = min(len(test_recon_err), len(test_pred_err))
    train_joint = np.stack([train_recon_err[:usable_train], train_pred_err[:usable_train]], axis=1)
    test_joint = np.stack([test_recon_err[:usable_test], test_pred_err[:usable_test]], axis=1)

    gmm = ErrorFusionGMM(n_components=cfg.gmm_components, random_state=cfg.seed)
    gmm.fit(train_joint)
    train_scores = gmm.score_samples(train_joint)
    test_scores = gmm.score_samples(test_joint)
    threshold = quantile_threshold(train_scores, 0.995)

    y_train_win = make_window_labels(bundle.train_labels, cfg.seq_len, cfg.stride)[:len(train_scores)]
    y_test_win = make_window_labels(bundle.test_labels, cfg.seq_len, cfg.stride)[:len(test_scores)]
    metrics_train = binary_metrics(train_scores, y_train_win, threshold)
    metrics_test = binary_metrics(test_scores, y_test_win, threshold)

    point_scores = window_to_point_scores(test_scores, cfg.seq_len, cfg.stride, len(bundle.test))
    point_labels = bundle.test_labels[:len(point_scores)]

    save_numpy(artifact_dir / "train_recon_error.npy", train_recon_err)
    save_numpy(artifact_dir / "test_recon_error.npy", test_recon_err)
    save_numpy(artifact_dir / "train_pred_error.npy", train_pred_err)
    save_numpy(artifact_dir / "test_pred_error.npy", test_pred_err)
    save_numpy(artifact_dir / "train_joint_error.npy", train_joint)
    save_numpy(artifact_dir / "test_joint_error.npy", test_joint)
    save_numpy(artifact_dir / "train_scores.npy", train_scores)
    save_numpy(artifact_dir / "test_scores.npy", test_scores)
    save_numpy(artifact_dir / "point_scores.npy", point_scores)
    save_numpy(artifact_dir / "point_labels.npy", point_labels)
    save_numpy(artifact_dir / "community_ids.npy", graph_prior.community_ids)
    save_numpy(artifact_dir / "edge_types.npy", graph_prior.edge_types)
    save_numpy(artifact_dir / "attention_train.npy", train_attn)
    save_numpy(artifact_dir / "attention_test.npy", test_attn)

    plot_scores(test_scores, y_test_win, plot_dir / "window_scores.png", "KG-STDAD window anomaly scores", threshold)
    plot_scores(point_scores, point_labels, plot_dir / "point_scores.png", "KG-STDAD point anomaly scores")
    plot_attention(test_attn, plot_dir / "spatial_attention.png", "KG-STDAD spatial attention map")

    payload = {
        "config": asdict(cfg),
        "device": device,
        "num_features": len(bundle.feature_names),
        "feature_names": bundle.feature_names,
        "threshold": threshold,
        "train_metrics": metrics_train,
        "test_metrics": metrics_test,
        "central_nodes": [int(v) for v in graph_prior.central_nodes],
        "ablation_flags": {
            "enable_temporal": cfg.enable_temporal,
            "enable_spatial": cfg.enable_spatial,
            "enable_kg": cfg.enable_kg,
        },
    }
    save_json(output_dir / "metrics.json", payload)
    save_json(output_dir / "config.json", cfg.to_dict())
    return payload
