"""
Physics-based simulator of the Paderborn University (PU) bearing test rig.

Why a simulator?
    The real PU dataset (~20 GB of .mat files) must be downloaded manually from
    https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter .
    The simulator reproduces the same operating conditions, bearing geometry and
    sampling rate, so the *whole pipeline* can be developed and tested without
    the download. `paderborn.py` loads the real files with the same interface.

Signal model (one segment, fs = 64 kHz, like the PU vibration channel):

    x(t) = shaft harmonics + motor torque ripple + PWM inverter tones
           + sum_i A_i * h(t - t_i)          <- bearing-defect impacts
           + broadband Gaussian noise

    * impacts repeat at the bearing characteristic frequency
        BPFO = (n/2) fr (1 - d/D cos a)   (outer race defect)
        BPFI = (n/2) fr (1 + d/D cos a)   (inner race defect)
      bearing 6203: n = 8 balls, d = 6.75 mm, D = 28.55 mm, a = 0
    * h(t) = sum of two damped structural resonances (~3.5 kHz and ~9 kHz)
    * inner-race impacts are amplitude-modulated by the rotating load zone
      (Stribeck load distribution) and attenuated by the longer transfer path
    * random slip (1-3 %) makes impact spacing slightly irregular
    * impact energy grows with speed (~fr) and radial force (~sqrt F)

Operating conditions (= domains) exactly as in the PU dataset:
    A: N15_M07_F10  1500 rpm, 0.7 Nm, 1000 N
    B: N09_M07_F10   900 rpm, 0.7 Nm, 1000 N
    C: N15_M01_F10  1500 rpm, 0.1 Nm, 1000 N
    D: N15_M07_F04  1500 rpm, 0.7 Nm,  400 N
"""
import numpy as np

FS = 64_000                      # Hz, PU vibration sampling rate
N_BALLS, D_BALL, D_PITCH = 8, 6.75, 28.55
CLASSES = ["Healthy", "OuterRace", "InnerRace"]

DOMAINS = {
    "A": dict(code="N15_M07_F10", rpm=1500, torque=0.7, force=1000),
    "B": dict(code="N09_M07_F10", rpm=900,  torque=0.7, force=1000),
    "C": dict(code="N15_M01_F10", rpm=1500, torque=0.1, force=1000),
    "D": dict(code="N15_M07_F04", rpm=1500, torque=0.7, force=400),
}


def char_freqs(fr):
    """Bearing characteristic frequencies (Hz) for shaft frequency fr."""
    r = D_BALL / D_PITCH
    return dict(BPFO=N_BALLS / 2 * fr * (1 - r), BPFI=N_BALLS / 2 * fr * (1 + r), FTF=fr / 2 * (1 - r))


class BearingInstance:
    """One physical bearing (PU uses several bearings per fault class, e.g. KA04, KA15...).
    Each has its own damage severity, resonance shift and slip irregularity."""

    def __init__(self, cls, rng):
        self.cls = cls
        self.severity = rng.uniform(0.7, 1.4)
        self.res_shift = rng.uniform(0.93, 1.07)     # mounting -> resonance shift
        self.jitter = rng.uniform(0.008, 0.03)        # slip / distributed damage
        self.imbalance = rng.uniform(0.5, 1.5)


def _impulse_response(fs, f1, f2, w2, length=0.004):
    tau = np.arange(int(length * fs)) / fs
    h = np.exp(-0.06 * 2 * np.pi * f1 * tau) * np.sin(2 * np.pi * f1 * tau)
    h += w2 * np.exp(-0.05 * 2 * np.pi * f2 * tau) * np.sin(2 * np.pi * f2 * tau)
    return h / np.abs(h).max()


def simulate_segment(cls, cond, bearing, rng, n=4096, fs=FS):
    rpm, M, F = cond["rpm"], cond["torque"], cond["force"]
    fr = rpm / 60.0 * (1 + rng.normal(0, 0.004))
    t = np.arange(n) / fs
    x = np.zeros(n)

    # 1) shaft harmonics (imbalance, misalignment) - grow with speed
    for k, a in zip((1, 2, 3), (0.10, 0.05, 0.03)):
        x += a * bearing.imbalance * (fr / 25) ** 2 * np.sin(2 * np.pi * k * fr * t + rng.uniform(0, 2 * np.pi))
    # 2) PMSM torque ripple: 4 pole pairs -> 6*fe ripple, amplitude ~ torque
    fe = 4 * fr
    x += 0.08 * (M / 0.7) * np.sin(2 * np.pi * 6 * fe * t + rng.uniform(0, 2 * np.pi))
    # 3) inverter PWM carrier (16 kHz) with sidebands +-2fe
    for df, a in ((0, 0.05), (2 * fe, 0.02), (-2 * fe, 0.02)):
        x += a * np.sin(2 * np.pi * (16_000 + df) * t + rng.uniform(0, 2 * np.pi))

    # 4) bearing-defect impacts
    f1, f2 = 3500 * bearing.res_shift, 9000 * bearing.res_shift
    if cls != 0:
        cf = char_freqs(fr)
        f_def = cf["BPFO"] if cls == 1 else cf["BPFI"]
        w2 = 0.8 if cls == 1 else 0.35            # IR: high freqs damped on longer path
        h = _impulse_response(fs, f1, f2, w2)
        energy = (fr / 25) ** 1.0 * (F / 1000) ** 0.5
        A0 = 2.2 * bearing.severity * energy * (1.0 if cls == 1 else 0.9)
        T = 1.0 / f_def
        tk = rng.uniform(0, T)
        phi = rng.uniform(0, 2 * np.pi)
        eps = 0.25 + 0.20 * (F / 1000)             # load-zone extent grows with force
        while tk < n / fs:
            amp = A0 * rng.lognormal(0, 0.25)
            if cls == 2:                            # rotating load zone (Stribeck)
                theta = 2 * np.pi * fr * tk + phi
                q = max(0.0, 1 - (1 - np.cos(theta)) / (2 * eps)) ** 1.5
                amp *= 0.15 + 0.85 * q
            i0 = int(tk * fs)
            seg = h[: n - i0]
            x[i0:i0 + len(seg)] += amp * seg
            tk += T * (1 + rng.normal(0, bearing.jitter))
    else:
        # healthy bearing: rare, weak random asperity contacts
        h = _impulse_response(fs, f1, f2, 0.6)
        for _ in range(rng.poisson(3)):
            i0 = rng.integers(0, n)
            seg = h[: n - i0]
            x[i0:i0 + len(seg)] += rng.uniform(0.1, 0.35) * seg

    # 5) broadband noise: mostly sensor/electrical, slightly speed dependent
    sigma = 0.25 * (0.8 + 0.2 * fr / 25)
    x += rng.normal(0, sigma, n)
    return x.astype(np.float32)


def make_domain(domain, n_per_class=600, n_bearings=5, seg_len=4096, seed=0):
    """Returns X [N, seg_len] and y [N] for one operating condition."""
    cond = DOMAINS[domain]
    rng = np.random.default_rng(seed)
    # bearings are physical objects: same bearings in every domain (fixed seed)
    brng = np.random.default_rng(12345)
    bearings = {c: [BearingInstance(c, brng) for _ in range(n_bearings)] for c in range(len(CLASSES))}
    X, y = [], []
    for c in range(len(CLASSES)):
        for i in range(n_per_class):
            b = bearings[c][i % n_bearings]
            X.append(simulate_segment(c, cond, b, rng, n=seg_len))
            y.append(c)
    return np.stack(X), np.array(y, dtype=np.int64)
