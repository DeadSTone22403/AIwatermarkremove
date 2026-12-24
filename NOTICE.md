# 第三方组件与许可

本项目以 CC BY-NC-SA 4.0 发布。以下组件与模型各自遵循其原始许可证，随本项目一同分发：

## 源自 OpenNoMark（CC BY-NC-SA 4.0）

- 项目：OpenNoMark — https://github.com/NanmiCoder/OpenNoMark
- 作者：NanmiCoder
- 使用范围：检测判定规则、几何阈值、专家融合与仲裁逻辑、校准参数
  （`models/assets/watermark_detector.json`、`gemini_detector.json`、星标 alpha 图）

## 模型权重

| 组件 | 来源 | 许可证 |
|---|---|---|
| OWLv2（owlv2-base-patch16-ensemble） | https://huggingface.co/google/owlv2-base-patch16-ensemble | Apache-2.0 |
| PP-OCRv5 mobile det / rec | https://huggingface.co/PaddlePaddle | Apache-2.0 |
| LaMa（lama_fp32.onnx） | https://huggingface.co/Carve/LaMa-ONNX ，原始实现 https://github.com/advimman/lama | Apache-2.0 |

## 运行时依赖

| 组件 | 许可证 |
|---|---|
| Microsoft .NET 10 / WPF | MIT |
| Microsoft.ML.OnnxRuntime（DirectML） | MIT |
| OpenCvSharp4 / OpenCvSharp4.runtime.win | Apache-2.0 |

## 说明

模型权重以 Apache-2.0 分发，可随本程序一并再分发；本项目自身代码与判定逻辑为 OpenNoMark 的衍生作品，
按 CC BY-NC-SA 4.0 的相同方式共享条款发布，不得用于商业用途。
