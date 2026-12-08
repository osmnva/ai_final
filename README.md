# Cross-Domain Fault Diagnosis with Deep Domain Adaptation (DDC / MMD)

Bearing-fault diagnosis for electric motors that is trained at one operating
condition (speed / load) and works at another **without target labels**.

* Feature extractor: 1-D CNN on raw 64 kHz vibration / acoustic segments
* Adaptation: **Deep Domain Confusion (DDC)** – MMD loss on a bottleneck layer
* Compared with: Source-only CNN, class-conditional MMD (LMMD/DSAN), DANN, target oracle
* Dataset: Paderborn University bearing dataset (real loader) + a physics-based
  simulator of the same rig (used when the 20 GB dataset is not available)
* Edge: ONNX export + INT8 quantization, size / MACs / latency

## Structure

```
src/simulator.py     physics-based PU-rig signal simulator (BPFO/BPFI impacts, resonances, noise)
src/paderborn.py     loader for the real Paderborn .mat files
src/dataset.py       segmentation, normalisation, train/test split, caching
src/models.py        CNN feature extractor, bottleneck (adaptation layer), classifier, GRL + discriminator
src/losses.py        MMD (linear, multi-kernel Gaussian), class-conditional LMMD
src/train.py         training loops: source_only / ddc / lmmd / dann / oracle, augmentation, metrics
run_experiments.py   all transfer tasks x methods x seeds  -> results/main_s*.jsonl
run_ablation.py      lambda sweep and linear-vs-Gaussian kernel
edge_export.py       ONNX FP32 / INT8, size, MACs, latency -> results/edge_<task>_<method>.json, edge/*.onnx
make_figures.py      all figures (figures/) and tables (results/summary.md)
```

## Quick start

```bash
pip install -r requirements.txt
python run_experiments.py --tasks A-B --seeds 0      # ~4 min on a laptop CPU
python run_experiments.py                            # full study (6 tasks x 5 methods x 3 seeds)
python run_ablation.py
python edge_export.py --task A-B --method ddc
python make_figures.py
```

### Using the real Paderborn data

Download the bearing archives (K001–K005, KA04 KA15 KA16 KA22 KA30, KI04 KI14 KI16 KI18 KI21) from
https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter, unpack into one folder, then

```bash
python run_experiments.py --data pu --root /path/to/paderborn --out main_pu
```

## Domains (operating conditions of the PU rig)

| Domain | Code | Speed | Load torque | Radial force |
|---|---|---|---|---|
| A | N15_M07_F10 | 1500 rpm | 0.7 Nm | 1000 N |
| B | N09_M07_F10 | 900 rpm | 0.7 Nm | 1000 N |
| C | N15_M01_F10 | 1500 rpm | 0.1 Nm | 1000 N |
| D | N15_M07_F04 | 1500 rpm | 0.7 Nm | 400 N |

Classes: Healthy, Outer-race fault, Inner-race fault.
