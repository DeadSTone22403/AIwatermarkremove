# OpenNoMarkSharp 模型契约（P0 产物）

导出脚本：`tools/convert/export_all.py`、`export_fix.py`、`export_lama2.py`
导出环境：`D:\pythonprograms\OpenNoMark\venv`（torch 2.6.0+cu124 / transformers 5.15.0）
对拍方式：PyTorch 推理结果 vs onnxruntime CPU 推理结果，同一输入比较 max abs diff。

| 模型 | 文件 | 体积 | 动态维度 | 数值对拍 |
|---|---|---|---|---|
| OWLv2 | `owlv2.onnx` | 586 MB | batch | logits 0.0 / boxes 2.8e-5 |
| PP-OCRv5 det | `ppocr_det.onnx` | 14 MB | H,W | 1.3e-7 |
| PP-OCRv5 rec | `ppocr_rec.onnx` | 30 MB | W | 5.3e-6 |
| LaMa | `lama.onnx` | 199 MB | 无（固定 512） | 2.2e-5（真实图） |

---

## 1. owlv2.onnx

输入
- `pixel_values` float32 `[B,3,960,960]`，RGB，直接 resize 到 960×960（PIL bilinear），
  归一化 CLIP：mean `[0.48145466,0.4578275,0.40821073]`，std `[0.26862954,0.26130258,0.27577711]`，
  rescale 1/255，CHW。
- `input_ids` int64 `[B,16]`、`attention_mask` int64 `[B,16]` —— 直接读 `owlv2_prompts.json`，
  已按 16 长度右侧补 0（mask 补 0）。B = 该组 prompt 数量。

输出
- `logits` float32 `[B,3600,1]`（每 prompt 自己的 patch 打分，sigmoid 后即 score）
- `pred_boxes` float32 `[B,3600,4]`，中心点格式 `(cx,cy,w,h)`，按 **max(H,W)** 归一化。

后处理（对应 `opennomark/detector.py`）
- score = sigmoid(logits)；score < query_threshold 丢弃；
- box = `(cx-w/2, cy-h/2, cx+w/2, cy+h/2) * max(orig_w, orig_h)`；
- 然后套用 `filter_watermarks` 的双 tier 聚类（corner_signature / generic_anywhere）。

注意：两组 prompt（corner 7 个、generic 4 个）在 Python 侧是**分两次推理**，C# 保持同样做法，
因为一次喂 11 个会让 logits 变成 `[11,3600,1]` 且内存翻倍。

## 2. ppocr_det.onnx

输入 `pixel_values` float32 `[1,3,H,W]`，BGR 通道序，规则：
- 长边缩放到 ≤960（`limit_type=max`），宽高各自向下取整到 32 的倍数；
- rescale 1/255，mean `[0.406,0.456,0.485]`、std `[0.225,0.224,0.229]`（BGR 顺序，勿换）。

输出 `logits` float32 `[1,1,h,w]` = 概率图（0..1）。

后处理（对应 transformers `PPOCRV5ServerDetImageProcessor`，参数 threshold=0.3、box_threshold=0.6、
unclip_ratio=1.5、min_size=3）：
1. `bitmap = prob > 0.3`
2. `cv2.findContours(bitmap*255, RETR_LIST, CHAIN_APPROX_SIMPLE)`
3. 每个 contour → `_get_mini_boxes`（minAreaRect 四点排序），短边 <3 丢弃
4. `_get_box_score`（polygon 内概率均值）< 0.6 丢弃
5. `_unclip`（面积/周长推出 offset，沿边法线外扩，平行边用中点法回退）→ 再取 minAreaRect，
   短边 < 5 丢弃
6. box 按 `dest_w/h` 缩放回原图

源码已 dump 在 `_dbg_det_*.txt`，C# 移植时逐行对照。

## 3. ppocr_rec.onnx

输入 `pixel_values` float32 `[1,3,48,W]`，RGB：
- 高度固定 48，宽度等比缩放，宽 >3200 时按 3200 截断；
- 不足 320 宽补 0（pad_size 48×320），再归一化（与 det 相同 mean/std，RGB 序 —— 以
  `_dbg_rec_processor_src.txt` 为准，P1 阶段核实）。

输出 `logits` float32 `[1,T,18385]`。

解码（对应 `post_process_text_recognition`）：
- 逐帧 argmax → 去连续重复 → 丢弃 index 0（blank）→ 用 `ppocr_charset.json` 查表；
- score = 被选中帧的 softmax 概率均值。**注意是 argmax 后的概率，不是 renormalize。**

## 4. lama.onnx

输入
- `image` float32 `[1,3,512,512]`，RGB **0..1**；
- `mask` float32 `[1,1,512,512]`，**1=待修补区域**。

输出 `output` float32 `[1,3,512,512]`，范围 **0..255**，使用前除以 255。

来源：`huggingface.co/Carve/LaMa-ONNX/lama_fp32.onnx`（与 `big-lama.pt` 同权重）。
**固定 512**：Inpainting 局部裁剪后需 resize 到 512，输出再 resize 回裁剪尺寸 ——
这是与原 Python 版唯一的算法偏差（原版按裁剪原始尺寸推理）。

原 TorchScript 无法直接导出：torch 2.6 的 legacy exporter 没有 `aten::fft_rfftn` 符号，
dynamo exporter 又不支持 ScriptModule，两条路都试过并记录在 `export.log`。

## 5. assets

- `watermark_detector.json` / `gemini_detector.json`：原样复用，不重新标定。
- `alpha48.bin` / `alpha96.bin`：float32 原始字节，48×48 / 96×96，C# 直接读成 float[,]。
- `ppocr_charset.json`：18385 项，index 0 = blank。
- `owlv2_prompts.json`：11 个标签的 token ids/attention mask（已补到 16）。

## 6. golden/

`index.json` + 逐图 PNG：Python 原流水线在 `examples/` 上的输出与元数据（boxes / status /
validation），C# 移植的验收基准。
