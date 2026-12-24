import os, sys
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
import torch.nn as nn

OUT = "D:/CSharpPrograms/OpenNoMarkSharp/models"
CACHE = "D:/pythonprograms/OpenNoMark/HF_Cache"

from transformers import Owlv2ForObjectDetection

m = Owlv2ForObjectDetection.from_pretrained(
    "google/owlv2-base-patch16-ensemble", cache_dir=CACHE).eval()


class W(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values, input_ids, attention_mask):
        o = self.m(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask)
        return o.logits, o.pred_boxes


w = W(m).eval()
pv = torch.zeros(1, 3, 960, 960)
ids = torch.zeros(1, 16, dtype=torch.long)
am = torch.ones(1, 16, dtype=torch.long)

dst = OUT + "/owlv2.onnx"
bak = OUT + "/owlv2_dynamic.onnx"
if os.path.exists(dst) and not os.path.exists(bak):
    os.replace(dst, bak)
    print("old dynamic model kept as owlv2_dynamic.onnx")

with torch.no_grad():
    torch.onnx.export(w, (pv, ids, am), dst, opset_version=17, dynamo=False,
                      input_names=["pixel_values", "input_ids", "attention_mask"],
                      output_names=["logits", "pred_boxes"],
                      do_constant_folding=True)
print("exported static batch=1:", round(os.path.getsize(dst) / 1048576, 1), "MB")

import onnxruntime as ort
so = ort.SessionOptions(); so.log_severity_level = 3
s = ort.InferenceSession(dst, sess_options=so, providers=["CPUExecutionProvider"])
with torch.no_grad():
    lo, pb = w(pv, ids, am)
o = s.run(None, {"pixel_values": pv.numpy(), "input_ids": ids.numpy(), "attention_mask": am.numpy()})
print("logits", tuple(o[0].shape), "maxdiff", float(abs(o[0] - lo.numpy()).max()))
print("boxes ", tuple(o[1].shape), "maxdiff", float(abs(o[1] - pb.numpy()).max()))
