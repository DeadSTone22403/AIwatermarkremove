import json, os, subprocess, sys, traceback
import numpy as np
import torch
import torch.nn as nn

CACHE = "D:/pythonprograms/OpenNoMark/HF_Cache"
OUT = "D:/CSharpPrograms/OpenNoMarkSharp/models"
PATH = OUT + "/lama.onnx"

logf = open(OUT + "/export.log", "a", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def ort_session(p):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(p, sess_options=so, providers=["CPUExecutionProvider"])


m = torch.jit.load(CACHE + "/hub/checkpoints/big-lama.pt", map_location="cpu").eval()
torch.manual_seed(0)
IMG = torch.randn(1, 3, 512, 512)
MSK = (torch.rand(1, 1, 512, 512) > 0.9).float()


def check(path, tag):
    sess = ort_session(path)
    names = [i.name for i in sess.get_inputs()]
    log("  inputs:", names, [i.shape for i in sess.get_inputs()])
    good = True
    for (h, wd) in [(512, 512), (664, 672)]:
        i2 = torch.randn(1, 3, h, wd)
        m2 = (torch.rand(1, 1, h, wd) > 0.9).float()
        with torch.no_grad():
            r2 = m(i2, m2).numpy()
        try:
            feeds = {names[0]: i2.numpy(), names[1]: m2.numpy()}
            o2 = sess.run(None, feeds)[0]
            d = float(np.abs(o2 - r2).max())
            log(f"  ORT {tag} {h}x{wd}", o2.shape, "maxdiff", d)
            if d > 5e-3:
                good = False
        except Exception as e:
            log("  ORT FAIL", h, wd, repr(e)[:200])
            good = False
    return good


# ---- attempt 1: dynamo exporter with dynamic shapes ----
def try_dynamo():
    log("== LaMa dynamo export ==")
    import onnxscript  # noqa: F401
    from torch.export import Dim

    class W(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, image, mask):
            return self.m(image, mask)

    w = W().eval()
    h = Dim("h")
    wd = Dim("w")
    torch.onnx.export(
        w, (IMG, MSK), PATH, dynamo=True,
        input_names=["image", "mask"], output_names=["output"],
        dynamic_shapes={"image": {2: h, 3: wd}, "mask": {2: h, 3: wd}},
        opset_version=18,
    )
    log("  exported", round(os.path.getsize(PATH) / 1048576, 1), "MB")
    return check(PATH, "dynamo")


# ---- attempt 2: prebuilt Carve LaMa ONNX ----
URLS = [
    "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
    "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama.onnx",
]


def try_download():
    log("== LaMa prebuilt download ==")
    for u in URLS:
        log("  try", u)
        r = subprocess.run(["curl", "-L", "--max-time", "600", "-sS", "-o", PATH + ".dl", u],
                           capture_output=True)
        sz = os.path.getsize(PATH + ".dl") if os.path.exists(PATH + ".dl") else 0
        log("  curl rc", r.returncode, "size", round(sz / 1048576, 1), "MB",
            r.stderr.decode(errors="ignore")[:200])
        if sz > 50 * 1048576:
            os.replace(PATH + ".dl", PATH)
            return check(PATH, "prebuilt")
    return False


mode = sys.argv[1]
try:
    if mode == "dynamo":
        ok = try_dynamo()
    else:
        ok = try_download()
    log("  RESULT", mode, "numerics_ok", ok)
    json.dump({"file": "lama.onnx", "input": ["image", "mask"], "mode": mode,
               "numerics_ok": bool(ok)}, open(OUT + "/lama_meta.json", "w"))
except Exception:
    log("!! FAIL", mode)
    log(traceback.format_exc()[:2500])
    sys.exit(1)
