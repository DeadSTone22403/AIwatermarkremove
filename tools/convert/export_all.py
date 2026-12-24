import json, os, sys, inspect, traceback
import numpy as np
import torch
import torch.nn as nn

CACHE = "D:/pythonprograms/OpenNoMark/HF_Cache"
ASRC = "D:/pythonprograms/OpenNoMark/opennomark/assets"
OUT = "D:/CSharpPrograms/OpenNoMarkSharp/models"
os.makedirs(OUT + "/assets", exist_ok=True)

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
    try:
        torch.onnx.export(mod, args, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(mod, args, path, **kw)
    log("  exported", os.path.basename(path), round(os.path.getsize(path) / 1048576, 1), "MB")


def ort_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


# ---------------- LaMa ----------------
def export_lama():
    log("== LaMa ==")
    m = torch.jit.load(CACHE + "/hub/checkpoints/big-lama.pt", map_location="cpu").eval()
    torch.manual_seed(0)
    img = torch.randn(1, 3, 512, 512)
    msk = (torch.rand(1, 1, 512, 512) > 0.9).float()
    with torch.no_grad():
        ref = m(img, msk)
    log("  torch out", tuple(ref.shape))
    path = OUT + "/lama.onnx"
    dynamic = True
    try:
        do_export(m, (img, msk), path, ["image", "mask"], ["output"],
                  {"image": {2: "h", 3: "w"}, "mask": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}})
        log("  dynamic axes: OK")
    except Exception as e:
        log("  dynamic FAILED:", repr(e)[:300])
        do_export(m, (img, msk), path, ["image", "mask"], ["output"])
        dynamic = False
        log("  static 512 fallback")

    sess = ort_session(path)
    ok = True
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
                ok = False
        except Exception as e:
            log("  ORT lama FAIL", h, wd, repr(e)[:250])
            ok = False
    if not ok and dynamic:
        log("  dynamic export numerically bad -> re-export static 512")
        do_export(m, (img, msk), path, ["image", "mask"], ["output"])
        dynamic = False
    json.dump({"file": "lama.onnx", "input": ["image", "mask"], "dynamic": dynamic},
              open(OUT + "/lama_meta.json", "w"))


# ---------------- OWLv2 ----------------
def export_owl():
    log("== OWLv2 ==")
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    mid = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(mid, cache_dir=CACHE)
    model = Owlv2ForObjectDetection.from_pretrained(mid, cache_dir=CACHE).eval()
    dbg("owlv2_proc", json.dumps(proc.to_dict(), default=str, indent=1))
    pp = getattr(type(proc), "post_process_grounded_object_detection", None)
    if pp:
        dbg("owlv2_post", inspect.getsource(pp))

    labels = ["watermark", "brand watermark", "logo", "icon", "symbol", "badge", "stamp",
              "text watermark", "logo watermark", "copyright watermark", "transparent watermark"]
    prompts = {}
    for lab in labels:
        try:
            enc = proc(text=[[lab]])
        except Exception:
            enc = proc.tokenizer(text=["a photo of a " + lab], padding="max_length",
                                 max_length=16, return_tensors="pt")
        prompts[lab] = {"input_ids": enc["input_ids"].tolist(),
                        "attention_mask": enc["attention_mask"].tolist()}
        log("  prompt", lab, tuple(enc["input_ids"].shape))
    json.dump(prompts, open(OUT + "/owlv2_prompts.json", "w", encoding="utf-8"), indent=1)

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values, input_ids, attention_mask):
            o = self.m(pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask)
            return o.logits, o.pred_boxes

    w = Wrap(model).eval()
    pv = torch.zeros(7, 3, 960, 960)
    ids = torch.zeros(7, 16, dtype=torch.long)
    am = torch.ones(7, 16, dtype=torch.long)
    with torch.no_grad():
        lo, pb = w(pv, ids, am)
    log("  logits", tuple(lo.shape), "pred_boxes", tuple(pb.shape))
    path = OUT + "/owlv2.onnx"
    do_export(w, (pv, ids, am), path, ["pixel_values", "input_ids", "attention_mask"],
              ["logits", "pred_boxes"],
              {"pixel_values": {0: "b"}, "input_ids": {0: "b"}, "attention_mask": {0: "b"},
               "logits": {0: "b"}, "pred_boxes": {0: "b"}})
    # ORT check with a 3-batch (dynamic batch sanity)
    sess = ort_session(path)
    pv3 = torch.zeros(3, 3, 960, 960)
    ids3 = torch.zeros(3, 16, dtype=torch.long)
    am3 = torch.ones(3, 16, dtype=torch.long)
    with torch.no_grad():
        lo3, pb3 = w(pv3, ids3, am3)
    o = sess.run(None, {"pixel_values": pv3.numpy(), "input_ids": ids3.numpy(),
                        "attention_mask": am3.numpy()})
    for i, ref in enumerate([lo3.numpy(), pb3.numpy()]):
        log("  ORT owl out", i, o[i].shape, "maxdiff", float(np.abs(o[i] - ref).max()))
    json.dump({"file": "owlv2.onnx", "image_size": 960, "text_len": 16,
               "labels_order": labels, "num_queries": int(pb.shape[1])},
              open(OUT + "/owlv2_meta.json", "w"))


# ---------------- PP-OCR ----------------
DET = "PaddlePaddle/PP-OCRv5_mobile_det_safetensors"
REC = "PaddlePaddle/PP-OCRv5_mobile_rec_safetensors"


def export_det():
    log("== PP-OCR det ==")
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    proc = AutoImageProcessor.from_pretrained(DET, cache_dir=CACHE)
    model = AutoModelForObjectDetection.from_pretrained(DET, cache_dir=CACHE).eval()
    dbg("det_proc", json.dumps(proc.to_dict(), default=str, indent=1))
    dbg("det_model_cfg", json.dumps(model.config.to_dict(), default=str, indent=1))
    for attr in ("post_process_object_detection", "_boxes_from_bitmap", "_get_mini_boxes",
                 "_unclip", "_get_box_score"):
        f = getattr(type(proc), attr, None)
        if f:
            dbg("det_" + attr, inspect.getsource(f))

    enc = proc(images=Image.new("RGB", (1024, 768)), return_tensors="pt")
    log("  proc keys", list(enc.keys()), "pixel_values", tuple(enc["pixel_values"].shape))
    pv = enc["pixel_values"]

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).logits

    w = Wrap(model).eval()
    with torch.no_grad():
        ref = w(pv)
    log("  logits", tuple(ref.shape))
    path = OUT + "/ppocr_det.onnx"
    dyn = True
    try:
        do_export(w, (pv,), path, ["pixel_values"], ["logits"],
                  {"pixel_values": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}})
    except Exception as e:
        log("  dynamic FAILED:", repr(e)[:250])
        do_export(w, (pv,), path, ["pixel_values"], ["logits"])
        dyn = False
    sess = ort_session(path)
    o = sess.run(None, {"pixel_values": pv.numpy().astype(np.float32)})[0]
    log("  ORT det", o.shape, "maxdiff", float(np.abs(o - ref.numpy()).max()))
    json.dump({"file": "ppocr_det.onnx", "dynamic": dyn,
               "mean_bgr": [0.406, 0.456, 0.485], "std_bgr": [0.225, 0.224, 0.229],
               "limit_side_len": 960, "limit_type": "max"},
              open(OUT + "/ppocr_det_meta.json", "w"))


def export_rec():
    log("== PP-OCR rec ==")
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForTextRecognition
    proc = AutoImageProcessor.from_pretrained(REC, cache_dir=CACHE)
    model = AutoModelForTextRecognition.from_pretrained(REC, cache_dir=CACHE).eval()
    cfg = proc.to_dict()
    chars = cfg.get("character_list")
    log("  character_list", "present" if chars else "missing", len(chars) if chars else 0)
    if chars:
        json.dump(chars, open(OUT + "/ppocr_charset.json", "w", encoding="utf-8"), ensure_ascii=False)
    dbg("rec_proc", json.dumps({k: v for k, v in cfg.items() if k != "character_list"},
                               default=str, indent=1))
    dbg("rec_model_cfg", json.dumps(model.config.to_dict(), default=str, indent=1))
    f = getattr(type(proc), "post_process_text_recognition", None)
    if f:
        dbg("rec_post_process_text_recognition", inspect.getsource(f))

    enc = proc(images=Image.new("RGB", (320, 48)), return_tensors="pt")
    log("  proc keys", list(enc.keys()), "pixel_values", tuple(enc["pixel_values"].shape))
    pv = enc["pixel_values"]

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).logits

    w = Wrap(model).eval()
    with torch.no_grad():
        ref = w(pv)
    log("  logits", tuple(ref.shape))
    path = OUT + "/ppocr_rec.onnx"
    dyn = True
    try:
        do_export(w, (pv,), path, ["pixel_values"], ["logits"],
                  {"pixel_values": {3: "w"}, "logits": {1: "t"}})
    except Exception as e:
        log("  dynamic FAILED:", repr(e)[:250])
        do_export(w, (pv,), path, ["pixel_values"], ["logits"])
        dyn = False
    sess = ort_session(path)
    o = sess.run(None, {"pixel_values": pv.numpy().astype(np.float32)})[0]
    log("  ORT rec", o.shape, "maxdiff", float(np.abs(o - ref.numpy()).max()))
    json.dump({"file": "ppocr_rec.onnx", "dynamic": dyn, "height": 48, "pad_width": 320,
               "max_image_width": 3200, "charset_size": len(chars) if chars else 0},
              open(OUT + "/ppocr_rec_meta.json", "w"))


def export_assets():
    import shutil
    for n in ["watermark_detector.json", "gemini_detector.json"]:
        shutil.copy(os.path.join(ASRC, n), os.path.join(OUT, "assets", n))
    for n, tag in [("gemini_alpha_48.npy", "alpha48"), ("gemini_alpha_96.npy", "alpha96")]:
        a = np.load(os.path.join(ASRC, n)).astype(np.float32)
        p = os.path.join(OUT, "assets", tag + ".bin")
        a.tofile(p)
        log("  alpha", tag, a.shape, "min", float(a.min()), "max", float(a.max()),
            "bytes", os.path.getsize(p))
    log("  assets done")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    log("---- run", mode, "----")
    fns = {"lama": export_lama, "owl": export_owl, "det": export_det,
           "rec": export_rec, "assets": export_assets}
    if mode == "all":
        for k in ["assets", "lama", "det", "rec", "owl"]:
            try:
                fns[k]()
            except Exception:
                log("!! FAIL", k)
                log(traceback.format_exc()[:2000])
        log("== DONE ==")
    else:
        try:
            fns[mode]()
        except Exception:
            log("!! FAIL", mode)
            log(traceback.format_exc()[:2000])
            sys.exit(1)
