# AIwatermarkRemove — 本地 AI 去水印（Windows 桌面版）

**English: [README.en.md](README.en.md)**

把 AI 生成图片上的可见水印（Gemini 星标、豆包/百度/通义等文字水印）擦掉，**全程在你自己的电脑上完成**，
不联网、不上传、不需要 Python 环境。

**这是 [OpenNoMark](https://github.com/NanmiCoder/OpenNoMark) 的 C# 重写版**：保留了原项目的算法与判定逻辑，
用 WPF + ONNX Runtime 替换掉 Python + FastAPI + React 的架构。

> 仓库地址：https://github.com/DeadSTone22403/AIwatermarkremove

![界面截图](assets/screenshot.png)

---

## 亮点

- **完全本地**：模型随程序分发，双击即用；不调用任何在线接口，图片不出本机。
- **AI 修复而非模糊**：三模型流水线（开放词表检测 → OCR 文本识别 → LaMa 生成式修补），修补区域由模型重绘，
  不是打码、不是涂抹。
- **极简 UI**：左侧队列 + 右侧预览，拖进来、点一下、拖滑块对比。中英双语、深浅色主题一键切换。
- **GPU 加速**：检测与识别走 DirectML（任意 DX12 显卡），修补走 CPU；笔记本 4050 上单张 15–30 秒。
- **批量 + 单张**：支持整批自动处理，也支持对某张图手动框选指定区域修复（可多框、可撤销）。
- **体积小**：自包含单文件程序 103 MB + 模型 830 MB，合计约 930 MB（原 Python 版发行包 5.5 GB）。
- **零依赖**：不需要装 .NET、不需要 Python、不需要 CUDA。

## 它是怎么工作的

```
输入图片
  ├─ Gemini 星标检测      模板匹配 + 边缘相关性，命中则用形状蒙版精确剥离
  ├─ OWLv2 开放词表检测   "watermark / logo / stamp" 等 11 个提示词，双通道几何过滤后取候选框
  ├─ PP-OCRv5 文字检测    识别文字水印，按词法（SAMPLE / PREVIEW / URL / @handle / 日期）与边距规则判级
  ↓  多专家融合 / 仲裁
  ├─ LaMa 局部修补        以水印为中心开 512×512 原生像素窗口，生成式重绘，羽化蒙版贴回
  ↓
  ├─ 残差复检             对修补后的图重跑产生该区域的专家，确认水印消失
输出图片
```

判定逻辑（几何阈值、聚类规则、词法表、胜负仲裁）逐行移植自 OpenNoMark，并与其 Python 输出做过回归比对。

## 系统要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10 1809+ / Windows 11，64 位 |
| 运行库 | 无（自包含，不需安装 .NET） |
| 内存 | 8 GB 以上（实测常驻约 800 MB） |
| 显卡 | 可选。有 DX12 显卡则自动用 DirectML 加速；无独显也能跑，单张约 40–60 秒 |
| 磁盘 | 约 1 GB |
| 网络 | 安装后不需要 |

显卡加速对检测阶段有效（约 2 倍）；修补模型（LaMa）因 DirectML 不支持其频域算子，固定在 CPU 上跑。

## 安装与使用

### 用安装包（推荐）

1. 下载 `AIwatermarkremove-0.1.0-setup.zip`，解压到任意位置；
2. 双击 `install.cmd`，会安装到 `%LOCALAPPDATA%\AIwatermarkremove` 并在桌面创建快捷方式；
3. 以后双击桌面图标即可。卸载运行安装目录里的 `uninstall.cmd`。

### 便携使用

解压后直接运行 `App\AIwatermarkremove.exe`，模型目录需与 `App` 同级。

### 基本操作

- **添加图片**：拖进窗口，或点「添加图片」；支持 PNG / JPG / JPEG / WEBP / BMP
- **开始自动处理**：整批自动检测并修复
- **手动框选修复**：对当前选中的图片拖出要修的区域（可多框、有编号），点「开始处理」执行
- **批量保存**：选目录，按「原文件名 + clean」批量导出；列表行右侧的下载图标可单独保存某一张
- **列表行**：右侧垃圾桶删除（有确认），下载图标在未处理时置灰

## 性能与精度

测试机：i7 + RTX 4050 Laptop（6 GB 显存），Windows 11。

| 指标 | 数值 |
|---|---|
| 单张耗时 | 15–30 秒（取决于是否需要 OWLv2 残差复检） |
| 启动 | 窗口 2 秒内出现，模型后台约 14 秒就绪 |
| 内存 | 约 800 MB |
| 覆盖样例 | 89 张跨 7 个平台（Gemini / 豆包 / 百度 / 通义 / 即梦 / 可灵 / 元宝） |
| 回归一致性 | 71 张与 Python 原版完全一致；其余差异为状态标签或个别多检出框，水印区 PSNR 69 dB |

## 从源码构建

需要 [.NET SDK 10](https://dotnet.microsoft.com/download)（仅构建时需要，运行时不需要）。

```bash
dotnet publish src/App/AIwatermarkremove.App.csproj -c Release -r win-x64 \
  --self-contained true -p:PublishSingleFile=true \
  -p:IncludeNativeLibrariesForSelfExtract=true \
  -p:EnableCompressionInSingleFile=true -o release/App
```

模型权重不随仓库分发，从 Release 附件下载后放到 `models/`：

```
models/
  owlv2.onnx          586 MB   OWLv2 开放词表检测（静态 batch=1）
  ppocr_det.onnx       14 MB   PP-OCRv5 文字检测
  ppocr_rec.onnx       30 MB   PP-OCRv5 文字识别
  lama.onnx           199 MB   LaMa 图像修补（固定 512 输入）
  assets/                     校准参数 / 星标 alpha 图
  ppocr_charset.json          识别词表（18385 项）
  owlv2_prompts.json          11 个提示词的 token id
```

模型的导出与验证脚本在 `tools/convert/`（Python + transformers，仅开发者需要）。

## 目录结构

```
src/Core/    图像处理、三个模型的推理与后处理、定位融合、流水线编排
src/App/     WPF 界面（主窗口、多语言文案、主题色板）
src/Cli/     命令行工具：批量处理 / 回归比对
tools/       模型导出与验证脚本（Python）
models/      模型权重与校准数据（不进版本库）
assets/      图标与截图
```

## 模型来源与许可

| 模型 | 来源 | 许可 |
|---|---|---|
| OWLv2 base | [google/owlv2-base-patch16-ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble) | Apache-2.0 |
| PP-OCRv5 mobile det/rec | [PaddlePaddle](https://huggingface.co/PaddlePaddle) | Apache-2.0 |
| LaMa | [Carve/LaMa-ONNX](https://huggingface.co/Carve/LaMa-ONNX)（原 [advimman/lama](https://github.com/advimman/lama)） | Apache-2.0 |

运行时依赖：ONNX Runtime（MIT）、OpenCvSharp4（Apache-2.0）、.NET（MIT）。

## 许可证

本项目是 [OpenNoMark](https://github.com/NanmiCoder/OpenNoMark)（作者 NanmiCoder）的衍生作品，
其算法、判定逻辑与校准数据均来自原项目。依照原项目许可证的 **相同方式共享** 条款，本项目同样以
**[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** 发布：

- **署名**：使用时须注明来源（本项目与 OpenNoMark）；
- **非商业**：不得用于商业用途；
- **相同方式共享**：修改后的作品须以相同许可证发布。

完整条款见 [LICENSE](LICENSE)。

## 致谢

- [NanmiCoder/OpenNoMark](https://github.com/NanmiCoder/OpenNoMark) — 原始算法与判定规则
- [GargantuaX/gemini-watermark-remover](https://github.com/GargantuaX/gemini-watermark-remover) — Gemini 星标逆向思路
- [transformers](https://github.com/huggingface/transformers)、[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)、[LaMa](https://github.com/advimman/lama) — 模型与参考实现

## 免责声明

本项目仅供个人学习与研究使用。请仅处理你拥有版权或已获授权的图片，不得用于去除他人作品的版权标识或
任何侵犯他人权益的场景。使用者需自行承担因使用本工具产生的一切法律责任。
