"""
Ablation studies on the two speed-transfer tasks (the core research question):
  1. trade-off weight lambda of the MMD loss  (0.1 ... 10)
  2. kernel: linear MMD (original DDC) vs multi-kernel Gaussian MMD

    python run_ablation.py
"""
import subprocess
import sys

tasks = ["A-B", "B-A"]
for lam in [0.1, 0.3, 3.0, 10.0]:          # lambda = 1.0 is already in the main run
    subprocess.run([sys.executable, "run_experiments.py", "--tasks", *tasks, "--methods", "ddc", "lmmd",
                    "--seeds", "0", "1", "2", "--lam", str(lam), "--out", "ablation_lambda", "--threads", "1"], check=True)
subprocess.run([sys.executable, "run_experiments.py", "--tasks", *tasks, "--methods", "ddc",
                "--seeds", "0", "1", "2", "--kernel", "linear", "--out", "ablation_kernel", "--threads", "1"], check=True)
