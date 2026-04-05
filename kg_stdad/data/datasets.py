from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


@dataclass
class DatasetBundle:
    train: np.ndarray
    test: np.ndarray
    train_labels: np.ndarray
    test_labels: np.ndarray
    feature_names: list[str]


def _validate_file(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {p}. Please download the dataset from its official source and pass a local path."
        )
    return p


def load_excel_dataset(
    file_path: str,
    train_row_start: int,
    train_row_end: int,
    test_row_start: int,
    feature_col_start: int,
    feature_col_end: int | None,
    label_col: int = -1,
) -> DatasetBundle:
    path = _validate_file(file_path)
    df = pd.read_excel(path)
    end = feature_col_end if feature_col_end is not None else len(df.columns)
    feat_df = df.iloc[:, feature_col_start:end].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    labels = pd.to_numeric(df.iloc[:, label_col], errors="coerce").fillna(0).astype(int).to_numpy()
    train = feat_df.iloc[train_row_start:train_row_end].to_numpy(dtype=np.float32)
    test = feat_df.iloc[test_row_start:].to_numpy(dtype=np.float32)
    train_labels = labels[train_row_start:train_row_end].astype(np.int32)
    test_labels = labels[test_row_start:test_row_start + len(test)].astype(np.int32)
    return DatasetBundle(train=train, test=test, train_labels=train_labels, test_labels=test_labels, feature_names=[str(c) for c in feat_df.columns])


def load_smd_dataset(train_path: str, test_path: str, label_path: str) -> DatasetBundle:
    train = np.loadtxt(_validate_file(train_path), delimiter=",", dtype=np.float32)
    test = np.loadtxt(_validate_file(test_path), delimiter=",", dtype=np.float32)
    try:
        labels = np.loadtxt(_validate_file(label_path), delimiter=",", dtype=np.int32)
    except Exception:
        labels = np.loadtxt(_validate_file(label_path), dtype=np.int32)
    labels = np.asarray(labels, dtype=np.int32).reshape(-1)
    if len(labels) < len(test):
        labels = np.pad(labels, (0, len(test) - len(labels)), constant_values=0)
    labels = labels[:len(test)]
    return DatasetBundle(
        train=train,
        test=test,
        train_labels=np.zeros(len(train), dtype=np.int32),
        test_labels=labels,
        feature_names=[f"feat_{i}" for i in range(train.shape[1])],
    )


def load_csv_dataset(
    file_path: str,
    feature_col_start: int,
    feature_col_end: int | None,
    label_col: int = 0,
    train_ratio: float = 0.67,
) -> DatasetBundle:
    path = _validate_file(file_path)
    df = pd.read_csv(path)
    labels = pd.to_numeric(df.iloc[:, label_col], errors="coerce").fillna(0).astype(int).to_numpy()
    end = feature_col_end if feature_col_end is not None else len(df.columns)
    feat_df = df.iloc[:, feature_col_start:end].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    data = feat_df.to_numpy(dtype=np.float32)
    split = int(len(data) * train_ratio)
    return DatasetBundle(
        train=data[:split],
        test=data[split:],
        train_labels=np.zeros(split, dtype=np.int32),
        test_labels=labels[split:split + len(data[split:])].astype(np.int32),
        feature_names=[str(c) for c in feat_df.columns],
    )


def standardize_bundle(bundle: DatasetBundle) -> DatasetBundle:
    scaler = StandardScaler()
    train = scaler.fit_transform(bundle.train).astype(np.float32)
    test = scaler.transform(bundle.test).astype(np.float32)
    keep = np.std(train, axis=0) > 1e-8
    keep_idx = np.where(keep)[0]
    return DatasetBundle(
        train=train[:, keep],
        test=test[:, keep],
        train_labels=bundle.train_labels,
        test_labels=bundle.test_labels,
        feature_names=[bundle.feature_names[i] for i in keep_idx],
    )


def make_window_labels(point_labels: np.ndarray, seq_len: int, stride: int) -> np.ndarray:
    labels = []
    for start in range(0, max(len(point_labels) - seq_len + 1, 0), stride):
        labels.append(int(np.max(point_labels[start:start + seq_len]) > 0))
    return np.asarray(labels, dtype=np.int32)


def window_to_point_scores(window_scores: np.ndarray, seq_len: int, stride: int, total_len: int) -> np.ndarray:
    sums = np.zeros(total_len, dtype=np.float64)
    counts = np.zeros(total_len, dtype=np.int32)
    for idx, score in enumerate(window_scores):
        start = idx * stride
        end = min(start + seq_len, total_len)
        sums[start:end] += score
        counts[start:end] += 1
    return (sums / np.maximum(counts, 1)).astype(np.float32)


class SlidingWindowDataset(Dataset):
    def __init__(self, data: np.ndarray, labels: np.ndarray, seq_len: int, stride: int, predict_next: bool = False):
        self.data = np.asarray(data, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int32)
        self.seq_len = int(seq_len)
        self.stride = int(stride)
        self.predict_next = predict_next
        extra = 1 if predict_next else 0
        self.starts = list(range(0, max(len(self.data) - self.seq_len - extra + 1, 0), self.stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int):
        start = self.starts[index]
        end = start + self.seq_len
        window = self.data[start:end]
        label = int(np.max(self.labels[start:end]) > 0)
        if self.predict_next:
            target = self.data[end]
            return window, target, label
        return window, window, label
