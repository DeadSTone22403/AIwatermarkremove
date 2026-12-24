"""Run the original Python pipeline over examples/ and dump golden outputs.

The C# port must reproduce these boxes/statuses and image output within tolerance.
"""
import json, os, sys, time, traceback

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = "D:/pythonprograms/OpenNoMark"
OUT = "D:/CSharpPrograms/OpenNoMarkSharp/models/golden"
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, ROOT)
os.environ["HF_HOME"] = ROOT + "/HF_Cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
torch.hub.set_dir(ROOT + "/HF_Cache")

from opennomark.pipeline import WatermarkRemovalPipeline

logf = open(OUT + "/golden.log", "w", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def main():
    pipeline = WatermarkRemovalPipeline(device=None, verbose=True)
    log("pipeline ready")
    items = []
    base = os.path.join(ROOT, "examples")
    for vendor in sorted(os.listdir(base)):
        vdir = os.path.join(base, vendor)
        if not os.path.isdir(vdir):
            continue
        for name in sorted(os.listdir(vdir)):
            if not name.lower().endswith(EXTS):
                continue
            src = os.path.join(vdir, name)
            stem = os.path.splitext(name)[0]
            dst = os.path.join(OUT, vendor + "__" + stem + ".png")
            t0 = time.time()
            try:
                _, meta = pipeline.process(src, dst)
                ms = int((time.time() - t0) * 1000)
                items.append({
                    "vendor": vendor,
                    "input": src,
                    "output": dst,
                    "status": meta.get("status"),
                    "boxes": [r.get("box") for r in meta.get("regions", [])],
                    "sources": [r.get("source") for r in meta.get("regions", [])],
                    "scores": [r.get("score") for r in meta.get("regions", [])],
                    "methods": meta.get("methods"),
                    "validation": meta.get("validation"),
                    "ms": ms,
                })
                log(f"OK {vendor}/{name} {ms}ms boxes={len(meta.get('regions', []))} "
                    f"status={meta.get('status')}")
            except Exception as e:
                items.append({"vendor": vendor, "input": src, "error": repr(e)[:300]})
                log("ERR", vendor, name, repr(e)[:200])
                log(traceback.format_exc()[:1200])
    json.dump(items, open(OUT + "/index.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    ok = sum(1 for i in items if "error" not in i)
    log(f"== golden done: {ok}/{len(items)} ==")


if __name__ == "__main__":
    main()
