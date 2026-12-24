import os
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
import torch, torch.nn as nn
OUT="D:/CSharpPrograms/AIwatermarkremove/models"
CACHE="D:/pythonprograms/OpenNoMark/HF_Cache"
from transformers import Owlv2ForObjectDetection
m=Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble",cache_dir=CACHE).eval()
class W(nn.Module):
    def __init__(s,m):
        super().__init__(); s.m=m
    def forward(s,pixel_values,input_ids,attention_mask):
        o=s.m(pixel_values=pixel_values,input_ids=input_ids,attention_mask=attention_mask)
        return o.logits,o.pred_boxes
w=W(m).eval()
B=4
pv=torch.zeros(B,3,960,960); ids=torch.zeros(B,16,dtype=torch.long); am=torch.ones(B,16,dtype=torch.long)
torch.onnx.export(w,(pv,ids,am),OUT+"/owlv2_b4.onnx",dynamo=False,opset_version=17,
  input_names=["pixel_values","input_ids","attention_mask"],output_names=["logits","pred_boxes"],
  do_constant_folding=True)
print("b4 exported", round(os.path.getsize(OUT+"/owlv2_b4.onnx")/1048576,1),"MB")
