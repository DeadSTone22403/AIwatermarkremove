import os
import onnx
from onnxconverter_common import float16

OUT = "D:/CSharpPrograms/OpenNoMarkSharp/models"
src = OUT + "/_owlv2_b4_fp32.onnx"

variants = {
    "A": dict(keep_io_types=True, disable_shape_infer=True),
    "B": dict(keep_io_types=True),
}
for name, kw in variants.items():
    m = onnx.load(src)
    try:
        m16 = float16.convert_float_to_float16(m, **kw)
    except Exception as e:
        print(name, "convert FAIL:", repr(e)[:160])
        continue
    dst = OUT + f"/owlv2_fp16_{name}.onnx"
    onnx.save(m16, dst)
    print(name, "saved", round(os.path.getsize(dst) / 1048576, 1), "MB")
    try:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        ort.InferenceSession(dst, sess_options=so, providers=["CPUExecutionProvider"])
        print(name, "loads OK on CPU")
    except Exception as e:
        print(name, "load FAIL:", repr(e)[:160])
