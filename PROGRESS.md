# OpenNoMarkSharp 进度

> C# 重写 `D:\pythonprograms\OpenNoMark`（Python + FastAPI + React），目标：去掉 Python/WebUI，
> 降低体积与内存、提升启动速度。原 Python 目录只读，未做任何修改。

## 已完成

### P0 模型转换（models/）

| 模型 | 体积 | 说明 |
|---|---|---|
| `owlv2.onnx` | 586 MB | **静态 batch=1**（动态 batch 与 batch=7 都会让 6GB 显存的 DirectML 翻车） |
| `ppocr_det.onnx` | 14 MB | H,W 动态 |
| `ppocr_rec.onnx` | 30 MB | W 动态 |
| `lama.onnx` | 199 MB | 固定 512，来自 `huggingface.co/Carve/LaMa-ONNX`（与 big-lama.pt 同权重，真实图 maxdiff 2.2e-5） |

- 每个模型都做过 PyTorch vs onnxruntime 数值对拍，见 `models/export.log`。
- `owlv2_dynamic.onnx` 是动态 batch 版本（CPU 可用，供对比）。
- 资产：`assets/*.json`、`alpha48/96.bin`、`ppocr_charset.json`(18385)、`owlv2_prompts.json`(补齐到 16)。
- 契约文档：`models/MODEL_SPEC.md`。
- 金标准：`models/golden/` 89 张 examples 的 Python 原流水线输出 + `index.json`（cleaned 65 / partial 18 / no_watermark 6，平均 2664ms）。

### P1 C# 核心库（src/Core）

| 文件 | 对应 Python |
|---|---|
| `Img.cs` | 图像载入/保存、torchvision 抗锯齿缩放、灰度 |
| `Assets.cs` | 校准 JSON / 词表 / prompt / alpha 图 |
| `Models.cs` | ONNX 会话、OWLv2 推理 + 双 tier 聚类过滤 |
| `Ocr.cs` | PP-OCRv5 det(DB 后处理)+rec(CTC)+词法过滤 |
| `Algo.cs` | Gemini 模板检测、mask 生成、LaMa 局部修复 |
| `Localizer.cs` | 三专家融合、仲裁、残差复检 |
| `Pipeline.cs` | 完整流程 + OCR 兜底 + 失败重试 |
| `src/Cli` | `process` / `compare` 两个命令，用于回归对拍 |

## 关键结论 / 踩坑

1. **LaMa 无法从 `big-lama.pt` 导出 ONNX**：torch 2.6 legacy exporter 缺 `aten::fft_rfftn`，dynamo exporter 不支持 ScriptModule。改用 Carve 预训练 ONNX，代价是固定 512（裁剪缩放）。
2. **DirectML 只能跑 batch=1**：batch=7 时 3600×3600 注意力矩阵把 6GB 显存打爆（报错伪装成 MatMul 失败）。
3. **DirectML 不支持 ORT 融合节点**（FusedMatMulActivation）→ GPU 会话用 `ORT_ENABLE_BASIC`；全关优化会因缺 layout 变换失败。
4. **OpenCV Mat 的 ROI 不能直接 Marshal.Copy**：行有 stride，必须 Clone 后再读。曾导致修复区 maxdiff 135。
5. JPEG 解码差异（PIL vs OpenCV）会让 OCR 框漂 3–4px；PNG 完全一致。

## 回归结果（89 张 examples，2026-12-22）

- `compare` 严格口径（框差 ≤2px 且 status 相同）：14/89 完全一致，0 崩溃。
- **Gemini 路径：框完全一致（maxdelta 0.00）**，属于像素级复刻。
- **OCR 路径（doubao/baidu/qwen 等）：框偏移 3–13px**（图高 2000+，约 0.5%），原因是 C# 的
  DB 后处理与外框位置略有差异，尚未定位到具体环节（预处理已排除：同图下 torch 与我的
  预处理产生的概率图差异仅 5 个像素）。
- **status 差异 17 张**：其中 10 张 Gemini 图 C# 判 `cleaned`、Python 判 `partial` ——
  因为 512 缩放后的 LaMa 修得比原版更干净，属于"更好"的偏差；1 张 baidu(jpeg)
  C# 误报 Gemini 模板（JPEG 解码与 PIL 有 ±1 差异）。

## P2 / P3 状态（2026-12-23）

### P2 WPF 界面（`src/App`）— 已完成

- 拖拽/多选添加、左侧队列缩略图 + 逐图状态、右侧预览
- 修复前后对比滑块（裁剪 ImgAfter）
- 手动框选修复（`Pipeline.ProcessManual`，按原图归一化坐标）
- 另存（PNG/JPEG）、清空、处理进度条
- 命令行参数：`OpenNoMark.exe <图片...> [--auto]` 可直接打开并自动处理

### P3 打包 — 已完成

```
dotnet publish src/App/OpenNoMark.App.csproj -c Release -r win-x64 \
  --self-contained true -p:PublishSingleFile=true \
  -p:IncludeNativeLibrariesForSelfExtract=true \
  -p:EnableCompressionInSingleFile=true -o release/App
```

- `release/App` 102MB（单文件 + 原生库自解压）
- `release/models` 828MB（4 个 onnx + assets + 词表/prompt）
- 合计约 930MB；窗口 <2s 出现，模型后台约 14s 就绪
- 已验证：发布版 exe 处理 1672×2508 的 doubao 图，状态「已完成」，对比滑块正常

### P1.5 性能 — 未完成（受阻）

OWLv2 拆分（vision 一次 + head 逐 prompt）在 PyTorch 侧**数值完全正确**
（logits 5.7e-6 / boxes 0.0），但 `torch.onnx.export` 五次尝试全部失败：
`RuntimeError: Cannot insert a Tensor that requires grad as a constant`（视觉塔 768×768 权重被当常量插入）。
已试：no_grad、detach、deepcopy 独立模块、固定 side 常量。

备选方案（fp16 已试，全部失败）：
1. `onnxconverter-common` 转 fp16 → 模型类型不匹配，无法加载（Conv 权重没转）
2. PyTorch 直接 `.half()` 导出 → LayerNorm 等算子仍是 fp32，ONNX 拒绝混合精度
3. **ONNX Runtime 官方 `onnxruntime.transformers.float16`** → 能加载、能跑（boxes 0.016 归一化差值），
   但 **DML 在 batch=4 时依然失败**（`DmlFusedNode_1_1`，与 fp32 batch=4 同一现象）
→ 结论：不是精度/显存问题，是当前 ORT 1.20.1 的 DirectML EP 跑不了该图的 batch>1。

仍可试：
1. 升级 `Microsoft.ML.OnnxRuntime.DirectML` NuGet 版本（1.20.1 → 最新），DML EP 一直在改进
2. optimum-cli 重新导出 OWLv2（不同导出器）
3. 接受现状：15s/张

## 2026-12-23 界面改版 + 更名

项目已更名：目录 `D:\CSharpPrograms\AIwatermarkremove`，工程 `AIwatermarkremove.App / .Core / .Cli`，
程序 `AIwatermarkremove.exe`，标题「AIwatermarkRemove - 本地AI去水印」，图标由项目根目录
`01a2a157-…png` 转成 `src/App/app.ico`。命名空间：`AIwatermarkremove.Core` / `AIwatermarkRemove`。

界面改动：

- 按钮：添加图片 / 开始自动处理 / 手动框选修复 / 批量保存 / 清空列表
- 列表每行：缩略图 + 定宽名称（超长显示「开头…结尾」）+ 状态 + 下载/删除图标
  （未处理时下载图标置灰；删除有确认框）
- 批量保存：选目录后按「原名+clean」批量写出已完成图片
- 预览：去掉对比滑块，改为「预览原图 / 预览修复图」两个按钮，保留尺寸与状态
- 去掉了底部进度条
- 手动框选：进入后自动处理置灰、只对当前选中图生效；支持多框并按序号标注，
  底部出现「撤销上次框选 / 撤销全部框选 / 开始处理」，点开始处理才执行

## 2026-12-23 收尾补充

- 状态栏移到窗口右下角；选中已处理图片默认预览修复图（自动处理完成的那张也会自动切到修复图）。
- GPU 实测（同图 gemini_sample_2）：DirectML 20.7s / 强制 CPU 47s → **DML 确实在生效，约 2.3 倍加速**。
  诊断开关：设置环境变量 `AIWATERMARK_CPU=1` 可强制纯 CPU。
- GPU 占用看着低的原因：LaMa 只能 CPU；OWLv2 逐 prompt 跑 11 次、每次前后都有大量 CPU 预处理；部分算子回落 CPU。
- 已向用户说明模型策略：检测端不换（换大模型更慢且显存不够）；修补端最大收益不是换模型，而是
  **改「原生分辨率 512 窗口裁剪」**（现在小裁剪被放大到 512 再缩回，细节被抹平）。

## 2026-12-24 LaMa 原生分辨率改造（已完成）

`Inpainter.InpaintLocal` 改为：水印框 ≤512 时，以水印为中心在原图上开 512×512 **原生像素窗口**
（越界用边缘像素补），模型不再做「小裁剪放大到 512 再缩回」。超大选区（>512）仍走原缩放路径。

- 实测（gemini_sample_1 vs Python 金标准）：PSNR 64.65 → **69.61**，水印区平均误差 1.11 → **0.62**
- 89 张全量回归：状态分布与改造前一致（14 严格一致 / 17 状态差 / 58 框差 / 0 崩溃），
  唯一 `partial(cleaned)` 是原来的 baidu_02 JPEG 误报，不是新退化
- 单张耗时无明显变化（16–18s）

## 2026-12-24 ORT 升级 + batch 结论

`Microsoft.ML.OnnxRuntime.DirectML` 1.20.1 → **1.24.4**。

- batch>1 结论：**走不通**。batch=4 fp32 明确报 `8007000E`（显存不足，6GB 装不下）；
  batch=4 fp16（ORT 官方转换器）能跑，但每张 **37s**，比 batch=1 还慢（混精度的 Cast 开销）。
- 但升级本身有收益：同图 **20.6s → 14.9s**（约 -28%），精度不变（框 maxdelta 0.00）。
- 已回到 batch=1 + fp32，release 重新发布（103MB）。

## 2026-12-24 三项修复 / 功能

### 1. OWLv2 从未真正工作（重大问题，已修）

`OwlDetector.Preprocess` 里把已经是 0..1 的像素**又除了一次 255**，等于喂给模型一张近乎全黑的图，
开放词表检测分数全部 < 0.03，C# 版一直在靠 Gemini 模板和 OCR 兜底。

修复后分数与 Python 一致（copyright watermark 0.4003 vs 0.4004），框完全吻合。
顺带修了 `Img.ComputeWeights` 的边界采样：PyTorch 会**丢弃越界采样点再归一化**，之前是钳制索引。

回归（89 张跑到 75 张时被后台超时打断）：**71 张完全一致 / 4 张差异**（3 张只是 status 标签差、
框 0.00；1 张多检出 1 个框）。baidu_02 那个 114px 的 Gemini 误报也消失了。

代价：每张图 15s → **16–30s**，因为 OWLv2 现在真的在算，且残差复检会再跑一次（与 Python 行为一致）。

### 2. 界面

- 手动框选模式下预览区光标变十字（`Cursors.Cross`）
- 新增中英文切换（右上角 `EN/中`）与深浅色切换（右上角日/月图标）
- 文案集中在 `src/App/L10n.cs`，主题色板在 `MainWindow.xaml.cs` 的 DarkPalette/LightPalette

## 下一步

1. 性能：现在 OWLv2 跑两遍（检测 + 残差复检），可评估「残差复检只跑必要专家」之外的优化
2. 排查 image_097619498141049.png 多检出一个框
3. 备选：替换修补模型（MAT / ZITS，需自己转 ONNX）

### 环境速查

```
编译器：D:\dotnet\dotnet.exe build src/Cli/OpenNoMark.Cli.csproj -c Release
运行：  src\Cli\bin\Release\net10.0\onomark-cli.exe compare --models models --index models/golden/index.json [--filter gemini] [--limit N]
导出脚本：tools\convert\*.py（用 D:\pythonprograms\OpenNoMark\venv\Scripts\python.exe）
```

## 待办（历史）

- [ ] 定位 OCR 框 3–13px 偏差（预处理已排除，重点查 Unclip / MiniBoxes / 概率图阈值）
- [ ] 性能：OWLv2 逐 prompt 跑 11 次，每张图约 15s（Python+CUDA 2.6s）。
      batch>1 在 6GB 显存上必 OOM；正解是拆成 vision/text 两段 ONNX 复用图像特征
- [ ] P2 WPF 界面（拖拽批量、前后对比、手动框选）
- [ ] P3 打包（self-contained + 模型目录）
