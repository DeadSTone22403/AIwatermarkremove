import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import torch
import torch.nn as nn
import numpy as np

OUT = "D:/CSharpPrograms/OpenNoMarkSharp/models"
CACHE = "D:/pythonprograms/OpenNoMark/HF_Cache"

from transformers import Owlv2ForObjectDetection

model = Owlv2ForObjectDetection.from_pretrained(
    "google/owlv2-base-patch16-ensemble", cache_dir=CACHE).eval()
vision = model.owlv2.vision_model


class VisionWrap(nn.Module):
    """pixel_values -> image_feats (1,3600,768), pred_boxes (1,3600,4)"""

    def __init__(self):
        super().__init__()
        self.v = vision
        self.ln = model.layer_norm
        self.box = model.box_predictor

    def forward(self, pixel_values):
        out = self.v(pixel_values=pixel_values, interpolate_pos_encoding=False)
        last = out[0]
        emb = self.v.post_layernorm(last)
        cls = torch.broadcast_to(emb[:, :1, :], emb[:, :-1, :].shape)
        emb = emb[:, 1:, :] * cls
        emb = self.ln(emb)
        b, n, d = emb.shape
        side = 60
        feature_map = emb.reshape(b, side, side, d)
        feats = feature_map.reshape(b, n, d)
        boxes = self.box(feats, feature_map)
        return feats, boxes


class HeadWrap(nn.Module):
    """image_feats + text -> logits (1,3600,num_queries)"""

    def __init__(self):
        super().__init__()
        self.t = model.owlv2.text_model
        self.proj = model.owlv2.text_projection
        self.cp = model.class_predictor

    def forward(self, image_feats, input_ids, attention_mask):
        t = self.t(input_ids=input_ids, attention_mask=attention_mask)
        text_embeds = self.proj(t[1])
        logits, _ = self.cp(image_feats, text_embeds)
        return logits


vw = VisionWrap().eval()
hw = HeadWrap().eval()

pv = torch.zeros(1, 3, 960, 960)
ids = torch.zeros(1, 16, dtype=torch.long)
am = torch.ones(1, 16, dtype=torch.long)

with torch.no_grad():
    ref_logits, ref_boxes = model(pixel_values=pv, input_ids=ids, attention_mask=am).logits, \
        model(pixel_values=pv, input_ids=ids, attention_mask=am).pred_boxes
    feats, boxes = vw(pv)
    logits = hw(feats, ids, am)

print("split shapes", tuple(feats.shape), tuple(boxes.shape), tuple(logits.shape))
print("vs full model: logits maxdiff", float((logits - ref_logits).abs().max()),
      "boxes maxdiff", float((boxes - ref_boxes).abs().max()))

with torch.no_grad():
    torch.onnx.export(vw, (pv,), OUT + "/owlv2_vision.onnx", dynamo=False, opset_version=17,
                      input_names=["pixel_values"], output_names=["image_feats", "pred_boxes"],
                      do_constant_folding=True)
    torch.onnx.export(hw, (feats, ids, am), OUT + "/owlv2_head.onnx", dynamo=False, opset_version=17,
                      input_names=["image_feats", "input_ids", "attention_mask"],
                      output_names=["logits"], do_constant_folding=True)
print("vision MB", round(os.path.getsize(OUT + "/owlv2_vision.onnx") / 1048576, 1))
print("head   MB", round(os.path.getsize(OUT + "/owlv2_head.onnx") / 1048576, 1))

import onnxruntime as ort
so = ort.SessionOptions(); so.log_severity_level = 3
s1 = ort.InferenceSession(OUT + "/owlv2_vision.onnx", sess_options=so, providers=["CPUExecutionProvider"])
o1 = s1.run(None, {"pixel_values": pv.numpy()})
print("ORT vision feats", o1[0].shape, "maxdiff", float(np.abs(o1[0] - feats.numpy()).max()),
      "boxes maxdiff", float(np.abs(o1[1] - boxes.numpy()).max()))
s2 = ort.InferenceSession(OUT + "/owlv2_head.onnx", sess_options=so, providers=["CPUExecutionProvider"])
o2 = s2.run(None, {"image_feats": o1[0], "input_ids": ids.numpy(), "attention_mask": am.numpy()})
print("ORT head logits", o2[0].shape, "maxdiff", float(np.abs(o2[0] - ref_logits.numpy()).max()))
