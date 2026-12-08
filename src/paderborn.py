"""
Loader for the REAL Paderborn University bearing dataset (Lessmeier et al., 2016).

Download (manually, ~20 GB as .rar archives, one per bearing):
    https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter
Unpack so that the folder looks like:
    <root>/K001/N15_M07_F10_K001_1.mat ... N15_M07_F10_K001_20.mat
    <root>/KA04/...
    <root>/KI04/...

Each .mat file = one 4-second measurement; channel 'vibration_1' is the
accelerometer on the bearing housing, sampled at 64 kHz (256 000 samples).

The same bearing set as most domain-adaptation papers on PU is used
(real, naturally developed damage; artificial damage excluded):
    Healthy   : K001 K002 K003 K004 K005
    OuterRace : KA04 KA15 KA16 KA22 KA30
    InnerRace : KI04 KI14 KI16 KI18 KI21
"""
import os
import glob
import numpy as np
import scipy.io

from .simulator import DOMAINS

BEARINGS = {
    0: ["K001", "K002", "K003", "K004", "K005"],
    1: ["KA04", "KA15", "KA16", "KA22", "KA30"],
    2: ["KI04", "KI14", "KI16", "KI18", "KI21"],
}


def read_vibration(path, channel="vibration_1"):
    mat = scipy.io.loadmat(path)
    key = [k for k in mat.keys() if not k.startswith("__")][0]
    Y = mat[key]["Y"][0, 0]
    for i in range(Y.shape[1]):
        if str(Y[0, i]["Name"][0]) == channel:
            return Y[0, i]["Data"].ravel().astype(np.float32)
    raise KeyError(f"{channel} not found in {path}")


def load_domain(root, domain, seg_len=4096, n_files=20, max_seg_per_file=None):
    """Cut every measurement into non-overlapping segments of seg_len samples.
    Returns X [N, seg_len], y [N]. Interface identical to simulator.make_domain."""
    code = DOMAINS[domain]["code"]
    X, y = [], []
    for cls, names in BEARINGS.items():
        for b in names:
            files = sorted(glob.glob(os.path.join(root, b, f"{code}_{b}_*.mat")))[:n_files]
            if not files:
                raise FileNotFoundError(f"No files for {code}_{b} in {root}/{b}")
            for f in files:
                sig = read_vibration(f)
                n_seg = len(sig) // seg_len
                if max_seg_per_file:
                    n_seg = min(n_seg, max_seg_per_file)
                for s in range(n_seg):
                    X.append(sig[s * seg_len:(s + 1) * seg_len])
                    y.append(cls)
    return np.stack(X), np.array(y, dtype=np.int64)
