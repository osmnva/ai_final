"""
Maximum Mean Discrepancy (MMD).

MMD^2(P,Q) = || E_P[phi(x)] - E_Q[phi(y)] ||^2_H
           = E[k(xs,xs')] + E[k(xt,xt')] - 2 E[k(xs,xt)]

i.e. the distance between the MEANS of source and target features after
mapping them into a reproducing-kernel Hilbert space H. With a characteristic
kernel (Gaussian) MMD = 0  <=>  the two distributions are identical.

    linear kernel   k(a,b) = a.b            -> compares only the means (DDC original)
    gaussian kernel k(a,b) = exp(-|a-b|^2 / (2 s^2)) -> compares all moments
    multi-kernel    sum of 5 gaussians with bandwidths s * {1/4,1/2,1,2,4}
                    (DAN, Long et al. 2015) -> robust to the choice of s
"""
import torch


def mmd_linear(fs, ft):
    delta = fs.mean(0) - ft.mean(0)
    return delta.dot(delta)


def mmd_rbf(fs, ft, n_kernels=5, mul=2.0, fix_sigma=None):
    n = fs.size(0)
    total = torch.cat([fs, ft], dim=0)
    d2 = torch.cdist(total, total).pow(2)
    if fix_sigma is not None:
        bw = fix_sigma
    else:  # median-like heuristic: mean pairwise distance (detached)
        m = total.size(0)
        bw = d2.detach().sum() / (m * m - m)
    bw = bw / (mul ** (n_kernels // 2))
    K = sum(torch.exp(-d2 / (bw * mul ** i)) for i in range(n_kernels))
    Kss, Ktt, Kst = K[:n, :n], K[n:, n:], K[:n, n:]
    return Kss.mean() + Ktt.mean() - 2 * Kst.mean()


def mmd(fs, ft, kernel="rbf"):
    return mmd_linear(fs, ft) if kernel == "linear" else mmd_rbf(fs, ft)


def _multi_kernel(fs, ft, n_kernels=5, mul=2.0):
    total = torch.cat([fs, ft], dim=0)
    d2 = torch.cdist(total, total).pow(2)
    m = total.size(0)
    bw = d2.detach().sum() / (m * m - m) / (mul ** (n_kernels // 2))
    return sum(torch.exp(-d2 / (bw * mul ** i)) for i in range(n_kernels))


def lmmd(fs, ft, ys, pt, n_classes=3):
    """Local (class-conditional) MMD, Zhu et al. 2020 (DSAN).
    Aligns P(z|y=c) of source and target for every class c separately,
    using true labels for source and soft predictions (pseudo-labels) for target.
    Fixes the main weakness of plain MMD: aligning the *marginal* distributions
    can map target class A onto source class B (negative transfer)."""
    n = fs.size(0)
    K = _multi_kernel(fs, ft)
    Kss, Ktt, Kst = K[:n, :n], K[n:, n:], K[:n, n:]
    ws = torch.nn.functional.one_hot(ys, n_classes).float()     # [n, C]
    wt = pt.detach()                                            # [n, C]
    present = (ws.sum(0) > 0) & (wt.argmax(1).bincount(minlength=n_classes) > 0)
    ws = ws / (ws.sum(0, keepdim=True) + 1e-8)
    wt = wt / (wt.sum(0, keepdim=True) + 1e-8)
    loss = 0.0
    for c in torch.nonzero(present).flatten():
        a, b = ws[:, c], wt[:, c]
        loss = loss + a @ Kss @ a + b @ Ktt @ b - 2 * a @ Kst @ b
    return loss / max(int(present.sum()), 1)
