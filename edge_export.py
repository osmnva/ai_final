"""
Edge deployment study: model size, compute, INT8 quantization, latency.

    python edge_export.py --task A-B --method ddc

Steps
 1. load the trained PyTorch model (FP32)
 2. count parameters and multiply-accumulate operations (MACs)
 3. export to ONNX (portable format for Jetson Nano / TensorRT, onnx2tf -> TFLite)
 4. post-training static INT8 quantization with onnxruntime, calibrated on
    UNLABELED target-domain data (available in the DA setting anyway)
 5. measure accuracy of FP32 vs INT8 and single-sample CPU latency

Jetson Nano:  trtexec --onnx=edge/model_fp32.onnx --fp16   (TensorRT engine)
Edge TPU:     onnx2tf -i model_fp32.onnx -oiqt  -> *_full_integer_quant.tflite
              edgetpu_compiler *_full_integer_quant.tflite
(these two steps need the target hardware / tools and are not run here)
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat

from src.models import Net
from src.dataset import get_domain

p = argparse.ArgumentParser()
p.add_argument("--task", default="A-B")
p.add_argument("--method", default="ddc")
p.add_argument("--data", default="sim")
p.add_argument("--root", default=None)
args = p.parse_args()
torch.set_num_threads(1)
os.makedirs("edge", exist_ok=True)
s, t = args.task.split("-")
_, src_te = get_domain(s, args.data, args.root)
tgt_tr, tgt_te = get_domain(t, args.data, args.root)

model = Net()
model.load_state_dict(torch.load(f"results/models/{args.task}_{args.method}.pt"))
model.eval()

# ---- parameters and MACs -------------------------------------------------
n_params = sum(p.numel() for p in model.parameters())
macs = 0
def hook(m, i, o):
    global macs
    if isinstance(m, torch.nn.Conv1d):
        macs += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0]
    elif isinstance(m, torch.nn.Linear):
        macs += m.in_features * m.out_features
hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (torch.nn.Conv1d, torch.nn.Linear))]
with torch.no_grad():
    model(torch.zeros(1, 1, 4096))
for h in hs: h.remove()

# ---- export ----------------------------------------------------------------
pt_path, fp32, int8 = "edge/model_fp32.pt", "edge/model_fp32.onnx", "edge/model_int8.onnx"
torch.save(model.state_dict(), pt_path)
torch.onnx.export(model, torch.zeros(1, 1, 4096), fp32, input_names=["x"], output_names=["logits"],
                  dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)


class Calib(CalibrationDataReader):
    def __init__(self, ds, n=300):
        self.it = iter([{"x": ds[i][0][None].numpy()} for i in range(n)])
    def get_next(self):
        return next(self.it, None)


quantize_static(fp32, int8, Calib(tgt_tr), quant_format=QuantFormat.QDQ,
                weight_type=QuantType.QInt8, activation_type=QuantType.QInt8)


def ort_eval(path, ds):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    X = torch.stack([ds[i][0] for i in range(len(ds))]).numpy()
    y = np.array([int(ds[i][1]) for i in range(len(ds))])
    pred = np.concatenate([sess.run(None, {"x": X[i:i + 256]})[0].argmax(1) for i in range(0, len(X), 256)])
    x1 = X[:1]
    for _ in range(20): sess.run(None, {"x": x1})
    t0 = time.perf_counter()
    for _ in range(300): sess.run(None, {"x": x1})
    lat = (time.perf_counter() - t0) / 300 * 1000
    return float((pred == y).mean()), lat


with torch.no_grad():
    X = torch.stack([tgt_te[i][0] for i in range(len(tgt_te))])
    y = torch.tensor([int(tgt_te[i][1]) for i in range(len(tgt_te))])
    acc_pt = float((model(X).argmax(1) == y).float().mean())
acc32, lat32 = ort_eval(fp32, tgt_te)
acc8, lat8 = ort_eval(int8, tgt_te)
mb = lambda f: os.path.getsize(f) / 1024 / 1024
res = dict(task=args.task, method=args.method, params=n_params, macs=macs,
           size_pt_mb=mb(pt_path), size_onnx_fp32_mb=mb(fp32), size_onnx_int8_mb=mb(int8),
           acc_pytorch_fp32=acc_pt, acc_onnx_fp32=acc32, acc_onnx_int8=acc8,
           latency_fp32_ms=lat32, latency_int8_ms=lat8,
           signal_window_ms=4096 / 64000 * 1000)
json.dump(res, open(f"results/edge_{args.task}_{args.method}.json", "w"), indent=2)
print(json.dumps(res, indent=2))
