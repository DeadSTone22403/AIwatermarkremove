# AIwatermarkRemove — Local AI Watermark Remover (Windows Desktop)

Removes visible watermarks from AI-generated images (the Gemini sparkle, Doubao / Baidu / Qwen text marks) —
**entirely on your own machine**. No network calls, no uploads, no Python environment required.

**This is a C# rewrite of [OpenNoMark](https://github.com/NanmiCoder/OpenNoMark)**. It keeps the original
algorithm and decision logic, and replaces the Python + FastAPI + React stack with WPF + ONNX Runtime.

**简体中文版：[README.md](README.md)**

![Screenshot](assets/screenshot.png)

---

## Highlights

- **Fully local**: models ship with the app, double-click to run. Images never leave your machine.
- **AI inpainting, not blurring**: a three-model pipeline (open-vocabulary detection → OCR → LaMa generative
  inpainting) repaints the region instead of covering it.
- **Minimal UI**: queue on the left, preview on the right. Drag in, click once, compare. Chinese/English and
  light/dark themes included.
- **GPU accelerated**: detection and recognition run on DirectML (any DX12 GPU); inpainting runs on CPU.
  15–30 s per image on a laptop RTX 4050.
- **Batch and manual**: process a whole queue automatically, or drag boxes over specific areas of one image
  (multiple boxes, undo supported).
- **Small footprint**: 103 MB self-contained executable + 830 MB models ≈ 930 MB total
  (the original Python release was 5.5 GB).
- **Zero dependencies**: no .NET, no Python, no CUDA install needed.

## How it works

```
input image
  ├─ Gemini sparkle detection   template matching + edge correlation, precise shape mask when matched
  ├─ OWLv2 open-vocabulary      candidate boxes from 11 prompts ("watermark / logo / stamp" …),
  │                             filtered by a two-tier geometric gate
  ├─ PP-OCRv5 text detection    lexical rules (SAMPLE / PREVIEW / URL / @handle / date) + edge proximity
  ↓  expert fusion / arbitration
  ├─ LaMa inpainting            a 512×512 native-pixel window centred on the mark, feathered mask blended back
  ↓
  ├─ residual validation        re-run the experts that produced the region to confirm the mark is gone
output image
```

The decision logic (geometric thresholds, clustering rules, lexical tables, arbitration) is a line-by-line port
of OpenNoMark and has been regression-tested against its Python output.

## Requirements

| Item | Requirement |
|---|---|
| OS | Windows 10 1809+ / Windows 11, 64-bit |
| Runtime | None (self-contained, .NET not required) |
| RAM | 8 GB+ (about 800 MB observed) |
| GPU | Optional. A DX12 GPU enables DirectML; without one it still runs, ~40–60 s per image |
| Disk | ~1 GB |
| Network | Not required after installation |

GPU acceleration applies to the detection stage (~2× faster). LaMa stays on CPU because DirectML does not
support its frequency-domain operators.

## Install and use

### Installer (recommended)

1. Download `AIwatermarkremove-0.1.0-setup.zip` and extract it anywhere;
2. Run `install.cmd` — it installs to `%LOCALAPPDATA%\AIwatermarkremove` and creates a desktop shortcut;
3. Launch from the desktop shortcut. To uninstall, run `uninstall.cmd` in the install folder.

### Portable

Extract and run `App\AIwatermarkremove.exe`; the `models` folder must sit next to `App`.

### Basics

- **Add images**: drag them in, or click "Add Images". PNG / JPG / JPEG / WEBP / BMP.
- **Auto Process**: detect and repair the whole queue.
- **Manual Fix**: drag over the areas to repair on the selected image (numbered boxes), then click "Start".
- **Save All**: choose a folder; files are written as `<original name>clean.<ext>`. The download icon on each
  row saves a single image.
- **Row actions**: trash icon removes an entry (with confirmation); download is greyed out until the image is
  processed.

## Performance and accuracy

Test machine: laptop RTX 4050 (6 GB VRAM), Windows 11.

| Metric | Value |
|---|---|
| Per image | 15–30 s (depends on whether the OWLv2 residual check runs) |
| Startup | window in under 2 s, models ready in ~14 s in the background |
| Memory | ~800 MB |
| Coverage | 89 sample images across 7 platforms (Gemini / Doubao / Baidu / Qwen / Jimeng / Kling / Yuanbao) |
| Regression | 71 images match the Python original exactly; remaining differences are status labels or one extra box. Watermark-region PSNR 69 dB |

## Build from source

Requires [.NET SDK 10](https://dotnet.microsoft.com/download) (build-time only).

```bash
dotnet publish src/App/AIwatermarkremove.App.csproj -c Release -r win-x64 \
  --self-contained true -p:PublishSingleFile=true \
  -p:IncludeNativeLibrariesForSelfExtract=true \
  -p:EnableCompressionInSingleFile=true -o release/App
```

Model weights are not stored in this repository. Download them from the release assets and place them in
`models/`:

```
models/
  owlv2.onnx          586 MB   OWLv2 open-vocabulary detector (static batch=1)
  ppocr_det.onnx       14 MB   PP-OCRv5 text detection
  ppocr_rec.onnx       30 MB   PP-OCRv5 text recognition
  lama.onnx           199 MB   LaMa inpainting (fixed 512 input)
  assets/                      calibration parameters / sparkle alpha maps
  ppocr_charset.json           recognition charset (18,385 entries)
  owlv2_prompts.json           token ids for the 11 prompts
```

Export and verification scripts live in `tools/convert/` (Python + transformers, developers only).

## Project layout

```
src/Core/    image processing, model inference and post-processing, region fusion, pipeline
src/App/     WPF UI (main window, localization, theme palettes)
src/Cli/     command-line tool: batch processing / regression comparison
tools/       model export and verification scripts (Python)
models/      weights and calibration data (not tracked by git)
assets/      icon and screenshots
```

## Models and licenses

| Model | Source | License |
|---|---|---|
| OWLv2 base | [google/owlv2-base-patch16-ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble) | Apache-2.0 |
| PP-OCRv5 mobile det/rec | [PaddlePaddle](https://huggingface.co/PaddlePaddle) | Apache-2.0 |
| LaMa | [Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX) (original [advimman/lama](https://github.com/advimman/lama)) | Apache-2.0 |

Runtime dependencies: ONNX Runtime (MIT), OpenCvSharp4 (Apache-2.0), .NET (MIT).

## License

This project is a derivative work of [OpenNoMark](https://github.com/NanmiCoder/OpenNoMark) by NanmiCoder;
its algorithm, decision logic and calibration data come from that project. Following the ShareAlike clause of
the original license, this project is released under
**[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**:

- **Attribution** — credit this project and OpenNoMark;
- **NonCommercial** — no commercial use;
- **ShareAlike** — derivatives must use the same license.

See [LICENSE](LICENSE) for the full text.

## Acknowledgements

- [NanmiCoder/OpenNoMark](https://github.com/NanmiCoder/OpenNoMark) — original algorithm and decision rules
- [GargantuaX/gemini-watermark-remover](https://github.com/GargantuaX/gemini-watermark-remover) — Gemini sparkle reverse-engineering
- [transformers](https://github.com/huggingface/transformers), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [LaMa](https://github.com/advimman/lama) — models and reference implementations

## Disclaimer

For personal learning and research use only. Only process images you own or are authorised to modify; do not
use this tool to remove copyright marks from other people's work. Users are responsible for any legal
consequences of their use.
