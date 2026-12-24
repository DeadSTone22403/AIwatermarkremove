import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
import torch
import torch.nn as nn

OUT = "D:/CSharpPrograms/AIwatermarkremove/models"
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

fp32 = OUT + "/_b4_fp32.onnx"
torch.onnx.export(w, (pv, ids, am), fp32, dynamo=False, opset_version=17,
                  input_names=["pixel_values", "input_ids", "attention_mask"],
                  output_names=["logits", "pred_boxes"], do_constant_folding=True)
print("fp32 b4:", round(os.path.getsize(fp32) / 1048576, 1), "MB")

import onnx
from onnxruntime.transformers import float16 as ort_fp16

m = onnx.load(fp32)
m16 = ort_fp16.convert_float_to_float16(m, keep_io_types=True)
dst = OUT + "/owlv2_fp16_b4.onnx"
onnx.save(m16, dst)
print("fp16 b4:", round(os.path.getsize(dst) / 1048576, 1), "MB")

import onnxruntime as ort
so = ort.SessionOptions()
so.log_severity_level = 3
try:
    s = ort.InferenceSession(dst, sess_options=so, providers=["CPUExecutionProvider"])
    print("load OK", [(i.name, i.type) for i in s.get_inputs()],
          [(o_.name, o_.type) for o_ in s.get_outputs()])
    feeds = {"pixel_values": pv.numpy(), "input_ids": ids.numpy(), "attention_mask": am.numpy()}
    r16 = s.run(None, feeds)
    s32 = ort.InferenceSession(fp32, sess_options=so, providers=["CPUExecutionProvider"])
    r32 = s32.run(None, feeds)
    print("logits maxdiff", float(np.abs(r32[0] - r16[0]).max()),
          "boxes maxdiff", float(np.abs(r32[1] - r16[1]).max()))
except Exception as e:
    print("verify FAIL:", repr(e)[:300])
