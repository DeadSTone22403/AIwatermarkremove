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


w = W(model).half().eval()
B = 4
pv = torch.zeros(B, 3, 960, 960, dtype=torch.float16)
ids = torch.zeros(B, 16, dtype=torch.long)
am = torch.ones(B, 16, dtype=torch.long)

with torch.no_grad():
    o = w(pv, ids, am)
print("fp16 eager ok:", [tuple(x.shape) for x in o], o[0].dtype)

dst = OUT + "/owlv2_fp16_b4.onnx"
torch.onnx.export(w, (pv, ids, am), dst, dynamo=False, opset_version=17,
                  input_names=["pixel_values", "input_ids", "attention_mask"],
                  output_names=["logits", "pred_boxes"], do_constant_folding=True)
print("fp16 model:", round(os.path.getsize(dst) / 1048576, 1), "MB")

try:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = ort.InferenceSession(dst, sess_options=so, providers=["CPUExecutionProvider"])
    print("meta:", [(i.name, i.type) for i in s.get_inputs()],
          [(o_.name, o_.type) for o_ in s.get_outputs()])
    r = s.run(None, {"pixel_values": pv.numpy(), "input_ids": ids.numpy(), "attention_mask": am.numpy()})
    print("CPU run ok:", [x.shape for x in r], r[0].dtype)
    with torch.no_grad():
        ref = w(pv, ids, am)
    print("logits maxdiff", float(np.abs(r[0].astype(np.float32) - ref[0].numpy().astype(np.float32)).max()))
except Exception as e:
    print("CPU verify FAIL:", repr(e)[:220])
