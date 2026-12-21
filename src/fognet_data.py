"""
Input cubes and labels for FogNet, shared by the training and evaluation scripts.

For each station-year key "{year}_{station}", prepare_base_case_data.py writes the cubes
data/ERA5_INPUT/ERA5_CUBE_{key}_PhG{1..5}.npy of shape (T, H, W, D), D stacking each
group's predictors at every input time, and label files
data/{lead}HOURS{tag}/TARGET/target{key}_{lead}.csv whose CubeRow column points at cube rows.
Inputs are standardised per variable with the mean and standard deviation of the
training station-years.
"""
import functools
import os

import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import Dataset
except (ImportError, OSError):   # allows use without PyTorch (label and data checks)
    torch, Dataset = None, object

GROUPS = ['PhG1', 'PhG2', 'PhG3', 'PhG4', 'PhG5']
CUBE_TEMPLATE = "ERA5_CUBE_{key}_{group}.npy"
TARGET_TEMPLATE = "target{key}_{lead}.csv"


def sample_keys(years, stations):
    """Station-year keys, year-major: ['2011_EICK', '2011_EIKN', ...]."""
    return [f"{y}_{s}" for y in years for s in stations]


def cube_dir(data_dir):
    """Folder of the input cubes."""
    return os.path.join(data_dir, "ERA5_INPUT")


def target_dir(data_dir, lead, label_tag=""):
    """Label folder; label_tag selects the label set ('' exact time, '_W3' fog within +/-3 h)."""
    return os.path.join(data_dir, f"{lead}HOURS{label_tag}", "TARGET")


def cube_files(data_dir, keys):
    """One list of per-key cube paths for each group, in GROUPS order."""
    return [[os.path.join(cube_dir(data_dir), CUBE_TEMPLATE.format(key=k, group=g)) for k in keys] for g in GROUPS]


def read_targets(data_dir, keys, lead, label_tag=""):
    """Label tables for the given keys, concatenated in key order (the sample order)."""
    frames = []
    for k in keys:
        df = pd.read_csv(os.path.join(target_dir(data_dir, lead, label_tag), TARGET_TEMPLATE.format(key=k, lead=lead)),
                         dtype={'InputDate': str, 'Date': str, 'Station': str})
        df['Key'] = k
        frames.append(df)
    non_empty = [f for f in frames if len(f)]          # station-years without samples add no rows
    return pd.concat(non_empty or frames[:1], ignore_index=True)


def load_split(data_dir, keys, lead, label_tag=""):
    """(cube file groups, cube rows per key, label table) for one split.

    Station-years without any sample (e.g. no archived observations) are left out.
    """
    targets = read_targets(data_dir, keys, lead, label_tag)
    counts = targets['Key'].value_counts()
    empty = [k for k in keys if counts.get(k, 0) == 0]
    if empty:
        print(f"Leaving out station-years without samples at lead {lead} h: {', '.join(empty)}")
    keys = [k for k in keys if counts.get(k, 0) > 0]
    rows = [targets.loc[targets['Key'] == k, 'CubeRow'].to_numpy(dtype=np.int64) for k in keys]
    return cube_files(data_dir, keys), rows, targets


def load_cube(path):
    """Memory-map a cube: rows are read from disk on demand, not loaded up front."""
    return np.load(path, mmap_mode='r')


def compute_norm_stats(file_groups, rows=None, chunk=64):
    """Per-variable mean and std over the given samples (all rows if rows is None) and grid points."""
    stats = []
    for files in file_groups:
        total, total_sq, count = None, None, 0
        for fi, path in enumerate(files):
            arr = load_cube(path)
            idx = np.arange(arr.shape[0]) if rows is None else rows[fi]
            for start in range(0, len(idx), chunk):
                block = np.asarray(arr[idx[start:start + chunk]], dtype=np.float64)
                s = block.sum(axis=(0, 1, 2))
                sq = (block ** 2).sum(axis=(0, 1, 2))
                total = s if total is None else total + s
                total_sq = sq if total_sq is None else total_sq + sq
                count += block.shape[0] * block.shape[1] * block.shape[2]
        mean = total / count
        std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 0.0))
        std[std < 1e-12] = 1.0
        stats.append((mean.astype(np.float32), std.astype(np.float32)))
    return stats


def save_norm_stats(path, stats):
    """Save the per-group (mean, std) pairs to an .npz file."""
    arrays = {}
    for g, (mean, std) in zip(GROUPS, stats):
        arrays[f"{g}_mean"], arrays[f"{g}_std"] = mean, std
    np.savez(path, **arrays)


def load_norm_stats(path):
    """Read the statistics written by save_norm_stats."""
    data = np.load(path)
    return [(data[f"{g}_mean"], data[f"{g}_std"]) for g in GROUPS]


class FogNetDataset(Dataset):
    """
    Samples from the 5 group cubes of a list of station-year files, as
    ((x_g1, ..., x_g5), label) with each x standardised and of shape (1, D, H, W).
    rows[fi] lists the cube rows of file fi that are samples, in label order.

    Cubes are memory-mapped; an LRU cache keeps up to max_cache_files open maps per group.
    """
    def __init__(self, file_groups, rows, labels, norm_stats, max_cache_files=None, log=None):
        assert len(file_groups) == len(GROUPS)
        assert len(rows) == len(file_groups[0])
        self._file_groups = file_groups
        self._rows = [np.asarray(r, dtype=np.int64) for r in rows]
        self._norm = norm_stats
        self._log = log or (lambda msg: None)
        cache_size = max_cache_files * len(GROUPS) if max_cache_files else None
        self._array_cache = functools.lru_cache(maxsize=cache_size)(self._load_file)

        # Cumulative sample counts per file, to map a sample index to (file, row)
        self._cum_sizes = list(np.cumsum([len(r) for r in self._rows]))
        self._total = int(self._cum_sizes[-1])
        for fi, r in enumerate(self._rows):
            if len(r) and r.max() >= self._array_cache(0, fi).shape[0]:
                raise ValueError(f"{self._file_groups[0][fi]}: label rows exceed the cube length")

        # Model input shapes (C, D, H, W), taken from one transformed sample
        first = next(fi for fi, r in enumerate(self._rows) if len(r))
        self.shapes = [tuple(self._get_row(g, first, 0).shape) for g in range(len(GROUPS))]

        if hasattr(labels, 'values'):
            labels = labels.values
        labels = np.asarray(labels, dtype=np.int64).ravel()
        if len(labels) != self._total:
            raise ValueError(f"{len(labels)} labels for {self._total} input samples")
        self.labels = torch.tensor(labels, dtype=torch.long) if torch is not None else labels

    def _load_file(self, group_idx, fi):
        path = self._file_groups[group_idx][fi]
        self._log(f"loading {GROUPS[group_idx]} {os.path.basename(path)}")
        return load_cube(path)

    def _file_and_local(self, idx):
        for fi, cum in enumerate(self._cum_sizes):
            if idx < cum:
                return fi, idx - (self._cum_sizes[fi - 1] if fi > 0 else 0)
        raise IndexError(f"Index {idx} out of range ({self._total} total samples)")

    def _get_row(self, group_idx, fi, local):
        mean, std = self._norm[group_idx]
        cube_row = self._rows[fi][local]
        row = (np.asarray(self._array_cache(group_idx, fi)[cube_row], dtype=np.float32) - mean) / std  # (H, W, D)
        row = np.ascontiguousarray(row.transpose(2, 0, 1)[None])                                        # (1, D, H, W)
        return torch.from_numpy(row) if torch is not None else row

    def __len__(self):
        return self._total

    def __getitem__(self, idx):
        fi, local = self._file_and_local(idx)
        return tuple(self._get_row(g, fi, local) for g in range(len(GROUPS))), self.labels[idx]
