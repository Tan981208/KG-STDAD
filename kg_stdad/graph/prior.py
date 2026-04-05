from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass
class GraphPrior:
    adjacency: np.ndarray
    depth_mask: np.ndarray
    edge_bias: np.ndarray
    community_ids: np.ndarray
    edge_types: np.ndarray
    central_nodes: list[int]


def build_correlation_graph(data: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(np.abs(corr).astype(np.float32))
    corr[corr < threshold] = 0.0
    np.fill_diagonal(corr, 1.0)
    return corr


def detect_communities(adj: np.ndarray) -> np.ndarray:
    graph = nx.from_numpy_array(adj)
    communities = list(nx.algorithms.community.louvain_communities(graph, seed=42))
    ids = np.zeros(graph.number_of_nodes(), dtype=np.int64)
    for cid, nodes in enumerate(communities):
        for node in nodes:
            ids[node] = cid
    return ids


def pick_central_nodes(adj: np.ndarray, community_ids: np.ndarray) -> list[int]:
    graph = nx.from_numpy_array(adj)
    degree = nx.degree_centrality(graph)
    centers = []
    for cid in np.unique(community_ids):
        nodes = np.where(community_ids == cid)[0]
        if len(nodes) == 0:
            continue
        centers.append(max(nodes, key=lambda node: degree.get(int(node), 0.0)))
    return centers


def compute_depth_mask(adj: np.ndarray, central_nodes: list[int], alpha: float, lambda_decay: float, tau: float) -> np.ndarray:
    graph = nx.from_numpy_array((adj > 0).astype(np.float32))
    n = adj.shape[0]
    depth = np.full((n, n), np.inf, dtype=np.float32)
    for i in range(n):
        for j in range(n):
            best = np.inf
            for center in central_nodes:
                try:
                    d1 = nx.shortest_path_length(graph, i, center)
                    d2 = nx.shortest_path_length(graph, center, j)
                    best = min(best, float(d1 + d2))
                except nx.NetworkXNoPath:
                    continue
            depth[i, j] = best
    powered = np.where(np.isfinite(depth), np.power(lambda_decay, depth), 0.0)
    return np.sqrt(alpha + np.maximum(0.0, powered - tau)).astype(np.float32)


def infer_edge_types(adj: np.ndarray, community_ids: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    edge_types = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(n):
            if i == j or adj[i, j] <= 0:
                continue
            if community_ids[i] == community_ids[j]:
                edge_types[i, j] = 1
            elif adj[i, j] >= 0.6:
                edge_types[i, j] = 2
            else:
                edge_types[i, j] = 3
    return edge_types


def encode_edge_bias(edge_types: np.ndarray, num_edge_types: int = 4) -> np.ndarray:
    n = edge_types.shape[0]
    out = np.zeros((n, n, num_edge_types), dtype=np.float32)
    for idx in range(num_edge_types):
        out[:, :, idx] = (edge_types == idx).astype(np.float32)
    return out


def build_graph_prior(data: np.ndarray, threshold: float, alpha: float, lambda_decay: float, tau: float) -> GraphPrior:
    adj = build_correlation_graph(data, threshold=threshold)
    community_ids = detect_communities(adj)
    central_nodes = pick_central_nodes(adj, community_ids)
    depth_mask = compute_depth_mask(adj, central_nodes, alpha=alpha, lambda_decay=lambda_decay, tau=tau)
    edge_types = infer_edge_types(adj, community_ids)
    edge_bias = encode_edge_bias(edge_types)
    return GraphPrior(
        adjacency=adj.astype(np.float32),
        depth_mask=depth_mask.astype(np.float32),
        edge_bias=edge_bias.astype(np.float32),
        community_ids=community_ids.astype(np.int64),
        edge_types=edge_types.astype(np.int64),
        central_nodes=central_nodes,
    )
