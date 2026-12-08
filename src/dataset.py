"""Builds train/test splits for one domain (operating condition), with caching."""
import os
import numpy as np
import torch
from torch.utils.data import TensorDataset
from sklearn.model_selection import train_test_split

from .simulator import make_domain
from . import paderborn

CACHE = os.path.join(os.path.dirname(__file__), "..", "data_cache")


def normalize(X):
    """Per-segment z-score: removes sensor gain / amplitude scale, keeps shape."""
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-8
    return ((X - mu) / sd).astype(np.float32)


def get_domain(domain, data="sim", root=None, n_per_class=1000, seg_len=4096, seed=0):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"{data}_{domain}_{n_per_class}_{seg_len}.npz")
    if os.path.exists(f):
        d = np.load(f)
        X, y = d["X"], d["y"]
    else:
        if data == "sim":
            # different seed per domain -> independent noise realisations
            X, y = make_domain(domain, n_per_class=n_per_class, seg_len=seg_len,
                               seed=1000 + ord(domain))
        else:
            X, y = paderborn.load_domain(root, domain, seg_len=seg_len)
        X = normalize(X)
        np.savez_compressed(f, X=X, y=y)
    # 70 % train / 30 % test, stratified. For a TARGET domain the train part is
    # used WITHOUT labels (unsupervised DA); labels are only used for testing.
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    to_ds = lambda a, b: TensorDataset(torch.from_numpy(a).unsqueeze(1), torch.from_numpy(b))
    return to_ds(Xtr, ytr), to_ds(Xte, yte)
