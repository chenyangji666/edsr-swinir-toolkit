# Changelog

## v3.0 clarity-first defaults - 2026-07-28

- 默认模式改为原始 EDSR 4x。
- 默认 EDSR 强度改为 100%。
- 默认关闭抗光晕。
- GUI 新增并默认选择“极致清晰”。
- 4K 均衡模式继续保留，用于控制文件体积和文字边缘。

## V2 working copy - 2026-07-28

### Added

- `edsr_engine.py` as the shared inference and image-processing engine.
- Context-crop tiling with a 384 pixel core and 48 pixel context.
- PPT mode with 4K target output, blend strength, ratio strategy and anti-halo processing.
- Text, balanced, photo and pure EDSR presets.
- `edsr_cli.py` with single-file and folder batch support.
- Batch `manifest.json` with model, device, timing, size and failure metadata.
- Local `models` directory and portable `config.json` model resolution.
- GUI controls for mode, target, strength, ratio, downscale, anti-halo, FP16 and model selection.
- CPU fallback, optional FP16 and OOM tile-size retry.
- Unicode-safe OpenCV file reading and writing.
- Alpha-channel preservation and shared near-white background removal.
- Seam metric, 30-page benchmark, GUI smoke test and PowerPoint validation scripts.
- 30-page 4K benchmark output and PowerPoint-verified test deck.

### Changed

- Default PPT output is 3840x2160 rather than the full 6688x3764 model output.
- Default downscale is Lanczos after focus-page A/B testing.
- The compatibility `edsr_remove_bg.py` now calls the shared CLI and engine.
- `启动EDSR.bat` now launches the V2 working copy by relative path.
- Desktop shortcut installation is explicit and creates a separate V2 shortcut.

### Fixed

- Removed direct overwrite of overlapping EDSR tiles.
- Removed per-tile `torch.cuda.empty_cache()` calls.
- Removed the hard-coded D-drive fallback from runtime model resolution.
- Fixed GUI worker-thread access to Tk variables by using a main-thread event queue.
- Fixed the CLI `--target 4k` alias.
- Prevented output paths from overwriting input files.

### Verification

- 5 core unit tests passed.
- GUI hidden initialization passed.
- CLI single-file and two-file batch tests passed.
- 30 of 30 sample pages completed.
- PowerPoint opened, saved and exported selected slides successfully.
- Embedded PPT media matched source PNG hashes 30 of 30.

### Safety

- Desktop source tool was not modified.
- Sample originals and legacy outputs were not modified.
- The original model file was copied, not moved.
