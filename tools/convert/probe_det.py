import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import torch
import onnxruntime as ort
from PIL import Image
from transformers import AutoImageProcessor

CACHE = "D:/pythonprograms/OpenNoMark/HF_Cache"
MODELS = "D:/CSharpPrograms/OpenNoMarkSharp/models"
DET = "PaddlePaddle/PP-OCRv5_mobile_det_safetensors"

import sys; img_path = sys.argv[1]
im = Image.open(img_path).convert("RGB")
print("image", im.size)

proc = AutoImageProcessor.from_pretrained(DET, cache_dir=CACHE)
enc = proc(images=im, return_tensors="pt")
pv_t = enc["pixel_values"]
target = enc["target_sizes"]
print("torch pv", tuple(pv_t.shape))

so = ort.SessionOptions(); so.log_severity_level = 3
sess = ort.InferenceSession(MODELS + "/ppocr_det.onnx", sess_options=so,
                            providers=["CPUExecutionProvider"])

def run(pv):
    out = sess.run(None, {"pixel_values": pv.astype(np.float32)})[0]
    return out

prob_t = run(pv_t.numpy())
boxes_t = proc.post_process_object_detection(
    type("O", (), {"last_hidden_state": torch.from_numpy(prob_t)})(),
    target_sizes=target)[0]
print("torch-path boxes:", boxes_t["boxes"].numpy().tolist()[:3], "scores", boxes_t["scores"].numpy()[:3])

# my C# preprocessing: BGR order, limit 960, floor to 32, mean/std BGR
arr = np.asarray(im).astype(np.float32)
bgr = arr[:, :, ::-1]
h, w = bgr.shape[:2]
scale = min(1.0, 960.0 / max(h, w))
nh = max(32, int(h * scale // 32 * 32))
nw = max(32, int(w * scale // 32 * 32))
import cv2
rz = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA) / 255.0
mean = np.array([0.406, 0.456, 0.485], dtype=np.float32)
std = np.array([0.225, 0.224, 0.229], dtype=np.float32)
t = ((rz - mean) / std).transpose(2, 0, 1)[None]
print("mine pv", t.shape)
prob_m = run(t)
print("prob map diff: max", float(np.abs(prob_m - prob_t).max()),
      "mean", float(np.abs(prob_m - prob_t).mean()),
      "bitmap-diff-pixels", int((np.abs(prob_m > 0.3) != np.abs(prob_t > 0.3)).sum()))
boxes_m = proc.post_process_object_detection(
    type("O", (), {"last_hidden_state": torch.from_numpy(prob_m)})(),
    target_sizes=target)[0]
print("mine-path boxes:", boxes_m["boxes"].numpy().tolist()[:3], "scores", boxes_m["scores"].numpy()[:3])
