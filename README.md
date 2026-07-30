# EDSR + SwinIR 图像超分辨率工具包

基于 EDSR 和 SwinIR 的图片 4 倍超分辨率放大工具，专为 PPT/文档类图片优化。

## 特性

- **双模型支持**：EDSR Baseline（快速 CNN，~2s/张）和 SwinIR-M（高质量 Transformer，~40s/张）
- **无接缝分块推理**：EDSR 上下文裁切 + SwinIR 加权平均融合
- **图片型 PPT 4K 输出**：超分结果与高质量插值混合，适配 PPT 16:9 比例
- **GPU 加速**：RTX 4060 实测 EDSR ~2s/张，SwinIR ~40s/张，峰值显存 <2GB
- **GUI + CLI 双入口**：拖拽操作或命令行批处理
- **中文路径支持**：Unicode 安全的图像读写（np.fromfile + cv2.imdecode）

## 性能对比（第 1 页 PPT 实测）

| 模型 | 速度 | 全页 Laplacian | 文字区域 | Logo 区域 | 接缝 |
|------|------|----------------|----------|-----------|------|
| EDSR v1.0 | ~2s | 65.7 | 131.9 | 261.6 | 2.39 (max) |
| EDSR v3.0 | ~2s | 65.6 | 131.8 | 261.2 | 1.08 (max) |
| **SwinIR-M** | ~40s | **82.0 (+25%)** | **214.1 (+62%)** | **284.3 (+9%)** | **1.67 (max)** |

## 环境要求

- Windows 11
- Python 3.12+
- PyTorch 2.5+ (CUDA)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install timm opencv-python numpy Pillow tkinterdnd2
```

## 模型权重

需自行下载放入 `models/` 目录（已加入 .gitignore）：

| 模型 | 文件名 | 大小 | 来源 |
|------|--------|------|------|
| EDSR Baseline x4 | `edsr_baseline_x4-6b446fab.pt` | 5.9 MB | [EDSR 官方](https://cv.snu.ac.kr/research/EDSR/) |
| SwinIR-M Classical x4 | `001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth` | 65 MB | [SwinIR GitHub Release](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0) |

## 使用方式

### GUI

双击 `启动EDSR.bat`，拖入图片或选择文件夹，选择模型和模式，点击"开始增强"。

GUI 支持：拖拽图片、多图/文件夹批处理、模型选择（EDSR/SwinIR-M）、PPT/照片/原始三种模式、4K/自定义输出尺寸、预设选择。

### CLI

```bash
# SwinIR 单张全尺寸
python edsr_cli.py input.png --model-name swinir --mode raw

# EDSR 批处理
python edsr_cli.py folder/ --model-name edsr --mode raw

# PPT 4K 模式
python edsr_cli.py folder/ --model-name swinir --mode ppt --target 4k

# 指定输出
python edsr_cli.py input.png --model-name swinir --mode raw --output result.png
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model-name` | `edsr` 或 `swinir` | `swinir` |
| `--mode` | `raw`（全尺寸）/ `ppt`（4K混合）/ `photo` | `raw` |
| `--target` | PPT 目标尺寸：`4k`, `4096`, `WxH` | `4k` |
| `--strength` | PPT 混合强度 0-1 | `1.0` |
| `--preset` | `text`/`balanced`/`photo`/`pure` | `pure` |
| `--swinir-tile` | SwinIR tile 大小 | `256` |
| `--swinir-tile-overlap` | SwinIR tile 重叠 | `32` |

## 项目结构

```
├── edsr_engine.py          # 统一推理引擎（模型加载+分块推理+PPT混合+IO）
├── swinir_network.py       # SwinIR 网络定义（timm 兼容导入）
├── edsr_cli.py             # 命令行接口
├── EDSR_GUI_Perfect.py     # Tkinter GUI（拖拽+模型选择）
├── config.json             # 默认配置
├── 启动EDSR.bat            # Windows 启动脚本
├── models/                 # 模型权重（不随仓库分发）
├── outputs/                # 输出目录
├── tests/                  # 回归、基准和验收脚本
└── benchmark_outputs/      # 30 页实测结果
```

## 致谢

- [EDSR](https://github.com/sanghyun-son/EDSR-PyTorch) - Enhanced Deep Residual Networks for Single Image Super-Resolution
- [SwinIR](https://github.com/JingyunLiang/SwinIR) - Image Restoration Using Swin Transformer

## License

MIT
