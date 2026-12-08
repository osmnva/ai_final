"""
Training procedures.

    source_only : min  CE(source)                                   (lower bound)
    ddc         : min  CE(source) + lambda * MMD(z_s, z_t)          (Tzeng et al. 2014)
    lmmd        : min  CE(source) + lambda * sum_c MMD(z_s|c, z_t|c) (Zhu et al. 2020, DSAN)
    dann        : min  CE(source) + lambda * BCE(domain)  via GRL   (Ganin et al. 2016)
    oracle      : min  CE(target, WITH labels)                      (upper bound)

Target labels are NEVER used by source_only / ddc / lmmd / dann during training or
model selection: the model after the last epoch is evaluated. The target test
accuracy is logged per epoch only to draw learning curves.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from .models import Net, DomainDiscriminator
from .losses import mmd, lmmd


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def lambda_schedule(p, lam):
    """Ramp-up 0 -> lam (Ganin et al.): avoids noisy adaptation while the
    features are still random at the beginning of training."""
    return lam * (2.0 / (1.0 + math.exp(-10 * p)) - 1.0)


def augment(x):
    """Label-preserving augmentation of raw vibration segments:
    random circular time shift (impact phase is arbitrary), random polarity
    (accelerometer mounting direction), +-10 % gain and small additive noise."""
    B, _, L = x.shape
    shifts = torch.randint(0, L, (B,))
    idx = (torch.arange(L)[None, :] + shifts[:, None]) % L
    x = torch.gather(x, 2, idx[:, None, :])
    sign = torch.where(torch.rand(B, 1, 1) < 0.5, -1.0, 1.0)
    gain = 1 + 0.1 * (2 * torch.rand(B, 1, 1) - 1)
    return x * sign * gain + 0.05 * torch.randn_like(x)


def infinite(loader):
    while True:
        for b in loader:
            yield b


@torch.no_grad()
def predict(model, ds, bs=256):
    model.eval()
    ys, ps, zs = [], [], []
    for x, y in DataLoader(ds, batch_size=bs):
        logits, z = model(x, return_feat=True)
        ys.append(y); ps.append(logits.argmax(1)); zs.append(z)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(zs)


def evaluate(model, ds):
    y, p, z = predict(model, ds)
    return dict(acc=accuracy_score(y, p), f1=f1_score(y, p, average="macro"),
                cm=confusion_matrix(y, p, labels=[0, 1, 2]).tolist())


@torch.no_grad()
def feature_mmd(model, ds_s, ds_t, n=600):
    """Domain discrepancy of the adaptation-layer features (eval mode)."""
    _, _, zs = predict(model, ds_s)
    _, _, zt = predict(model, ds_t)
    g = torch.Generator().manual_seed(0)
    zs = zs[torch.randperm(len(zs), generator=g)[:n]]
    zt = zt[torch.randperm(len(zt), generator=g)[:n]]
    return float(mmd(zs, zt, "rbf"))


def train(method, src_tr, tgt_tr, src_te=None, tgt_te=None, epochs=25, bs=64, lr=1e-3,
          lam=1.0, kernel="rbf", seed=0, aug=True, log=True):
    set_seed(seed)
    model = Net()
    params = list(model.parameters())
    disc = None
    if method == "dann":
        disc = DomainDiscriminator()
        params += list(disc.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    train_set = tgt_tr if method == "oracle" else src_tr
    src_loader = DataLoader(train_set, batch_size=bs, shuffle=True, drop_last=True)
    tgt_iter = infinite(DataLoader(tgt_tr, batch_size=bs, shuffle=True, drop_last=True))
    steps = len(src_loader)
    hist = []
    for ep in range(epochs):
        model.train()
        if disc: disc.train()
        tot = dict(cls=0.0, da=0.0)
        for i, (xs, ys) in enumerate(src_loader):
            p = (ep * steps + i) / (epochs * steps)
            lam_p = lambda_schedule(p, lam)
            if aug:
                xs = augment(xs)
            if method in ("source_only", "oracle"):
                loss_cls = F.cross_entropy(model(xs), ys)
                loss_da = torch.zeros(())
            else:
                xt, _ = next(tgt_iter)                         # target labels discarded
                logits, z = model(torch.cat([xs, xt]), return_feat=True)
                zs, zt = z[:bs], z[bs:]
                loss_cls = F.cross_entropy(logits[:bs], ys)
                if method == "ddc":
                    loss_da = lam_p * mmd(zs, zt, kernel)
                elif method == "lmmd":
                    pt = F.softmax(logits[bs:], dim=1)
                    loss_da = lam_p * lmmd(zs, zt, ys, pt)
                elif method == "dann":
                    d_logit = disc(z, alpha=lam_p)
                    d_lab = torch.cat([torch.ones(bs), torch.zeros(bs)])
                    loss_da = F.binary_cross_entropy_with_logits(d_logit, d_lab)
                else:
                    raise ValueError(method)
            loss = loss_cls + loss_da
            opt.zero_grad(); loss.backward(); opt.step()
            tot["cls"] += loss_cls.item(); tot["da"] += float(loss_da.detach())
        sched.step()
        rec = dict(epoch=ep + 1, loss_cls=tot["cls"] / steps, loss_da=tot["da"] / steps)
        if src_te is not None:
            rec["src_acc"] = evaluate(model, src_te)["acc"]
        if tgt_te is not None:
            rec["tgt_acc"] = evaluate(model, tgt_te)["acc"]
            rec["mmd"] = feature_mmd(model, src_te if src_te is not None else src_tr, tgt_te)
        hist.append(rec)
        if log:
            print(f"  [{method}] ep{ep+1:02d} cls={rec['loss_cls']:.3f} da={rec['loss_da']:.4f} "
                  f"src={rec.get('src_acc', 0):.3f} tgt={rec.get('tgt_acc', 0):.3f} "
                  f"mmd={rec.get('mmd', 0):.4f}", flush=True)
    return model, hist
