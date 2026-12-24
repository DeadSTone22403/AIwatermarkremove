import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import torch
import torch.nn as nn

OUT = "D:/CSharpPrograms/OpenNoMarkSharp/models"
CACHE = "D:/pythonprograms/OpenNoMark/HF_Cache"

from transformers import Owlv2ForObjectDetection

model = Owlv2ForObjectDetection.from_pretrained(
    "google/owlv2-base-patch16-ensemble", cache_dir=CACHE).eval()


class W(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values, input_ids, attention_mask):
        o = self.m(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask)
        return o.logits, o.pred_boxes


w = W(model).eval()
B = 4
pv = torch.zeros(B, 3, 960, 960)
ids = torch.zeros(B, 16, dtype=torch.long)
am = torch.ones(B, 16, dtype=torch.long)

fp32 = OUT + "/_owlv2_b4_fp32.onnx"
torch.onnx.export(w, (pv, ids, am), fp32, dynamo=False, opset_version=17,
                  input_names=["pixel_values", "input_ids", "attention_mask"],
                  output_names=["logits", "pred_boxes"], do_constant_folding=True)
print("fp32 batch4:", round(os.path.getsize(fp32) / 1048576, 1), "MB")

import onnx
from onnxconverter_common import float16

m = onnx.load(fp32)
m16 = float16.convert_float_to_float16(m, keep_io_types=True)
dst = OUT + "/owlv2_fp16_b4.onnx"
onnx.save(m16, dst)
print("fp16 batch4:", round(os.path.getsize(dst) / 1048576, 1), "MB")

try:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    feeds = {"pixel_values": pv.numpy(), "input_ids": ids.numpy(), "attention_mask": am.numpy()}
    s32 = ort.InferenceSession(fp32, sess_options=so, providers=["CPUExecutionProvider"])
    s16 = ort.InferenceSession(dst, sess_options=so, providers=["CPUExecutionProvider"])
    o32 = s32.run(None, feeds)
    o16 = s16.run(None, feeds)
    print("logits maxdiff", float(np.abs(o32[0] - o16[0]).max()),
          "boxes maxdiff", float(np.abs(o32[1] - o16[1]).max()))
except Exception as e:
    print("CPU fp16 verify skipped:", repr(e)[:200])
