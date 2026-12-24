import copy
import json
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
vision = model.owlv2.vision_model

prompts = json.load(open(OUT + "/owlv2_prompts.json", encoding="utf-8"))
ids = torch.tensor([prompts["watermark"]["input_ids"]], dtype=torch.long)
am = torch.tensor([prompts["watermark"]["attention_mask"]], dtype=torch.long)


class VisionWrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.v = copy.deepcopy(vision)
        self.ln = copy.deepcopy(model.layer_norm)
        self.box = copy.deepcopy(model.box_predictor)

    def forward(self, pixel_values):
        out = self.v(pixel_values=pixel_values, interpolate_pos_encoding=False)
        emb = self.v.post_layernorm(out[0])
        cls = torch.broadcast_to(emb[:, :1, :], emb[:, :-1, :].shape)
        emb = self.ln(emb[:, 1:, :] * cls)
        b, n, d = emb.shape
        feature_map = emb.reshape(b, 60, 60, d)
        feats = feature_map.reshape(b, n, d)
        boxes = self.box(feats.detach(), feature_map.detach())
        return feats, boxes


class HeadWrap(nn.Module):
    def __init__(self):
        super().__init__()
        self.t = copy.deepcopy(model.owlv2.text_model)
        self.proj = copy.deepcopy(model.owlv2.text_projection)
        self.cp = copy.deepcopy(model.class_predictor)

    def forward(self, image_feats, input_ids, attention_mask):
        t = self.t(input_ids=input_ids, attention_mask=attention_mask)
        text_embeds = self.proj(t[1])
        b = input_ids.shape[0]
        query_embeds = text_embeds.reshape(b, 1, text_embeds.shape[-1])
        query_mask = (input_ids[..., 0] > 0).unsqueeze(-1)
        logits, _ = self.cp(image_feats, query_embeds, query_mask)
        return logits


vw = VisionWrap().eval()
hw = HeadWrap().eval()
pv = torch.zeros(1, 3, 960, 960)

with torch.no_grad():
    full = model(pixel_values=pv, input_ids=ids, attention_mask=am)
    ref_logits, ref_boxes = full.logits, full.pred_boxes
    feats, boxes = vw(pv)
    logits = hw(feats, ids, am)
print("split shapes", tuple(feats.shape), tuple(boxes.shape), tuple(logits.shape),
      "ref", tuple(ref_logits.shape))
print("vs full: logits maxdiff", float((logits - ref_logits).abs().max()),
      "boxes maxdiff", float((boxes - ref_boxes).abs().max()))

torch.set_grad_enabled(False)
torch.onnx.export(vw, (pv,), OUT + "/owlv2_vision.onnx", dynamo=False, opset_version=17,
                  input_names=["pixel_values"], output_names=["image_feats", "pred_boxes"],
                  do_constant_folding=True)
torch.onnx.export(hw, (feats.detach(), ids, am), OUT + "/owlv2_head.onnx", dynamo=False, opset_version=17,
                  input_names=["image_feats", "input_ids", "attention_mask"],
                  output_names=["logits"], do_constant_folding=True)
print("vision MB", round(os.path.getsize(OUT + "/owlv2_vision.onnx") / 1048576, 1))
print("head   MB", round(os.path.getsize(OUT + "/owlv2_head.onnx") / 1048576, 1))

import onnxruntime as ort
so = ort.SessionOptions()
so.log_severity_level = 3
s1 = ort.InferenceSession(OUT + "/owlv2_vision.onnx", sess_options=so, providers=["CPUExecutionProvider"])
o1 = s1.run(None, {"pixel_values": pv.numpy()})
print("ORT vision", o1[0].shape, "feats maxdiff", float(np.abs(o1[0] - feats.numpy()).max()),
      "boxes maxdiff", float(np.abs(o1[1] - boxes.numpy()).max()))
s2 = ort.InferenceSession(OUT + "/owlv2_head.onnx", sess_options=so, providers=["CPUExecutionProvider"])
o2 = s2.run(None, {"image_feats": o1[0], "input_ids": ids.numpy(), "attention_mask": am.numpy()})
print("ORT head", o2[0].shape, "logits maxdiff", float(np.abs(o2[0] - ref_logits.numpy()).max()))
