import json, os, sys, inspect, traceback
import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn as nn

CACHE = "D:/pythonprograms/OpenNoMark/HF_Cache"
OUT = "D:/CSharpPrograms/OpenNoMarkSharp/models"

logf = open(OUT + "/export.log", "a", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


def dbg(name, text):
    open(f"{OUT}/_dbg_{name}.txt", "w", encoding="utf-8").write(text)


def do_export(mod, args, path, inames, onames, dyn=None):
    kw = dict(opset_version=17, input_names=inames, output_names=onames, do_constant_folding=True)
    if dyn:
        kw["dynamic_axes"] = dyn
    torch.onnx.export(mod, args, path, dynamo=False, **kw)
    log("  exported", os.path.basename(path), round(os.path.getsize(path) / 1048576, 1), "MB")


def ort_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


# ---------------- LaMa ----------------
def patch_fft_symbolics():
    import torch.onnx.symbolic_opset17 as s17
    helper = getattr(s17, "_fft_helper", None)
    log("  _fft_helper present:", helper is not None)
    if helper is None:
        return []

    def _fftn(g, self, s, dim, norm):
        return helper(g, self, s, dim, norm, 1)

    ok = []
    for name in ["aten::fft_rfftn", "aten::fft_irfftn"]:
        try:
            torch.onnx.register_custom_op_symbolic(name, _fftn, 17)
            ok.append(name)
        except Exception as e:
            log("  register FAIL", name, repr(e)[:150])
    log("  registered:", ok)
    return ok


def export_lama():
    log("== LaMa (fix) ==")
    m = torch.jit.load(CACHE + "/hub/checkpoints/big-lama.pt", map_location="cpu").eval()
    torch.manual_seed(0)
    img = torch.randn(1, 3, 512, 512)
    msk = (torch.rand(1, 1, 512, 512) > 0.9).float()
    path = OUT + "/lama.onnx"

    patch_fft_symbolics()
    dynamic = True
    try:
        do_export(m, (img, msk), path, ["image", "mask"], ["output"],
                  {"image": {2: "h", 3: "w"}, "mask": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}})
        log("  dynamic export OK")
    except Exception as e:
        log("  dynamic export FAILED:", repr(e)[:300])
        do_export(m, (img, msk), path, ["image", "mask"], ["output"])
        dynamic = False
        log("  static 512 export OK")

    sess = ort_session(path)
    good = True
    for (h, wd) in [(512, 512), (664, 672)]:
        i2 = torch.randn(1, 3, h, wd)
        m2 = (torch.rand(1, 1, h, wd) > 0.9).float()
        with torch.no_grad():
            r2 = m(i2, m2).numpy()
        try:
            o2 = sess.run(None, {"image": i2.numpy(), "mask": m2.numpy()})[0]
            d = float(np.abs(o2 - r2).max())
            log("  ORT lama", h, "x", wd, o2.shape, "maxdiff", d)
            if d > 1e-3:
                good = False
        except Exception as e:
            log("  ORT lama FAIL", h, wd, repr(e)[:200])
            good = False
    json.dump({"file": "lama.onnx", "input": ["image", "mask"], "dynamic": dynamic,
               "numerics_ok": bool(good)}, open(OUT + "/lama_meta.json", "w"))
    return good


# ---------------- det ----------------
def export_det():
    log("== PP-OCR det (fix) ==")
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    det = "PaddlePaddle/PP-OCRv5_mobile_det_safetensors"
    proc = AutoImageProcessor.from_pretrained(det, cache_dir=CACHE)
    model = AutoModelForObjectDetection.from_pretrained(det, cache_dir=CACHE).eval()
    src = inspect.getsource(type(proc))
    dbg("det_processor_src", src)
    for attr in ("resize", "preprocess", "_boxes_from_bitmap", "_get_mini_boxes", "_unclip",
                 "_get_box_score"):
        f = getattr(type(proc), attr, None)
        if f:
            dbg("det_" + attr, inspect.getsource(f))

    enc = proc(images=Image.new("RGB", (1024, 768)), return_tensors="pt")
    pv = enc["pixel_values"]
    log("  pixel_values", tuple(pv.shape), "target_sizes", enc.get("target_sizes"))

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).last_hidden_state

    w = Wrap(model).eval()
    with torch.no_grad():
        ref = w(pv)
    log("  det logits", tuple(ref.shape))
    path = OUT + "/ppocr_det.onnx"
    dyn = True
    try:
        do_export(w, (pv,), path, ["pixel_values"], ["logits"],
                  {"pixel_values": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}})
    except Exception as e:
        log("  dynamic FAILED:", repr(e)[:200])
        do_export(w, (pv,), path, ["pixel_values"], ["logits"])
        dyn = False
    sess = ort_session(path)
    o = sess.run(None, {"pixel_values": pv.numpy().astype(np.float32)})[0]
    log("  ORT det", o.shape, "maxdiff", float(np.abs(o - ref.numpy()).max()))
    json.dump({"file": "ppocr_det.onnx", "dynamic": dyn, "limit_side_len": 960},
              open(OUT + "/ppocr_det_meta.json", "w"))


# ---------------- rec ----------------
def export_rec():
    log("== PP-OCR rec (fix) ==")
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForTextRecognition
    rec = "PaddlePaddle/PP-OCRv5_mobile_rec_safetensors"
    proc = AutoImageProcessor.from_pretrained(rec, cache_dir=CACHE)
    model = AutoModelForTextRecognition.from_pretrained(rec, cache_dir=CACHE).eval()
    dbg("rec_processor_src", inspect.getsource(type(proc)))
    chars = proc.to_dict().get("character_list")
    if chars:
        json.dump(chars, open(OUT + "/ppocr_charset.json", "w", encoding="utf-8"), ensure_ascii=False)
    log("  charset", len(chars) if chars else "MISSING")

    enc = proc(images=Image.new("RGB", (320, 48)), return_tensors="pt")
    pv = enc["pixel_values"]

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).last_hidden_state

    w = Wrap(model).eval()
    with torch.no_grad():
        ref = w(pv)
    log("  rec logits", tuple(ref.shape))
    path = OUT + "/ppocr_rec.onnx"
    dyn = True
    try:
        do_export(w, (pv,), path, ["pixel_values"], ["logits"],
                  {"pixel_values": {3: "w"}, "logits": {1: "t"}})
    except Exception as e:
        log("  dynamic FAILED:", repr(e)[:200])
        do_export(w, (pv,), path, ["pixel_values"], ["logits"])
        dyn = False
    sess = ort_session(path)
    o = sess.run(None, {"pixel_values": pv.numpy().astype(np.float32)})[0]
    log("  ORT rec", o.shape, "maxdiff", float(np.abs(o - ref.numpy()).max()))
    json.dump({"file": "ppocr_rec.onnx", "dynamic": dyn, "height": 48, "pad_width": 320,
               "charset_size": len(chars) if chars else 0},
              open(OUT + "/ppocr_rec_meta.json", "w"))


# ---------------- owl prompts padded to 16 ----------------
def pad_owl_prompts():
    log("== OWLv2 prompts pad ==")
    p = OUT + "/owlv2_prompts.json"
    d = json.load(open(p, encoding="utf-8"))
    out = {}
    for lab, v in d.items():
        ids = list(v["input_ids"][0])
        am = list(v["attention_mask"][0])
        pad = 16 - len(ids)
        out[lab] = {"input_ids": ids + [0] * pad, "attention_mask": am + [0] * pad}
        log("  ", lab, len(ids), "-> 16")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    mode = sys.argv[1]
    log("---- fix", mode, "----")
    try:
        if mode == "lama":
            ok = export_lama()
            log("  lama numerics_ok", ok)
        elif mode == "det":
            export_det()
        elif mode == "rec":
            export_rec()
        elif mode == "prompts":
            pad_owl_prompts()
    except Exception:
        log("!! FAIL", mode)
        log(traceback.format_exc()[:2000])
        sys.exit(1)
