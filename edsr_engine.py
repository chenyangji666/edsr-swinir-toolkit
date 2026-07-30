'''Shared EDSR inference engine for GUI, CLI, and benchmarks.'''

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from swinir_network import SwinIR, build_swinir_classical_x4
from hat_network import HAT, build_hat_classical_x4


MODEL_SCALE = 4
SUPPORTED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}
DEFAULT_CONFIG: dict[str, Any] = {
    'model_path': 'models/edsr_baseline_x4-6b446fab.pt',
    'swinir_model_path': 'models/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth',
    'hat_model_path': 'models/HAT_SRx4_ImageNet-pretrain.pth',
    'default_model': 'edsr',
    'default_mode': 'raw',
    'default_target': '3840x2160',
    'default_strength': 1.00,
    'tile_core': 384,
    'tile_context': 48,
    'swinir_tile': 256,
    'swinir_tile_overlap': 32,
    'hat_tile': 256,
    'hat_tile_overlap': 32,
    'ratio_strategy': 'stretch',
    'downscale': 'lanczos',
    'anti_halo': False,
    'anti_halo_amount': 0.35,
    'use_fp16': False,
    'output_dir': 'outputs',
}
ProgressCallback = Callable[[int, int, str], None]


class MeanShift(nn.Conv2d):
    def __init__(self, rgb_mean=(0.4488, 0.4371, 0.4040), sign=-1):
        super().__init__(3, 3, 1)
        std = torch.tensor([1.0, 1.0, 1.0])
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
        self.bias.data = sign * torch.tensor(rgb_mean) / std
        for parameter in self.parameters():
            parameter.requires_grad = False


class ResBlock(nn.Module):
    def __init__(self, n_feats=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class EDSROfficial(nn.Module):
    def __init__(self, n_resblocks=16, n_feats=64, scale=MODEL_SCALE):
        super().__init__()
        if scale != 4:
            raise ValueError('The bundled EDSR architecture supports x4 only')
        self.sub_mean = MeanShift(sign=-1)
        self.add_mean = MeanShift(sign=1)
        self.head = nn.Sequential(nn.Conv2d(3, n_feats, 3, padding=1))
        body = [ResBlock(n_feats) for _ in range(n_resblocks)]
        body.append(nn.Conv2d(n_feats, n_feats, 3, padding=1))
        self.body = nn.Sequential(*body)
        self.tail = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(n_feats, n_feats * 4, 3, padding=1),
                nn.PixelShuffle(2),
                nn.Conv2d(n_feats, n_feats * 4, 3, padding=1),
                nn.PixelShuffle(2),
            ),
            nn.Conv2d(n_feats, 3, 3, padding=1),
        )

    def forward(self, x):
        x = self.sub_mean(x)
        head = self.head(x)
        body = head + self.body(head)
        return self.add_mean(self.tail(body))


@dataclass
class ProcessResult:
    image: np.ndarray
    metadata: dict[str, Any]


def load_config(config_path: str | Path | None = None) -> tuple[dict[str, Any], Path]:
    base_dir = Path(__file__).resolve().parent
    path = Path(config_path).expanduser().resolve() if config_path else base_dir / 'config.json'
    config = dict(DEFAULT_CONFIG)
    if path.exists():
        with path.open('r', encoding='utf-8-sig') as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f'Config must be a JSON object: {path}')
        config.update(loaded)
    return config, path


def save_config(config: dict[str, Any], config_path: str | Path) -> None:
    path = Path(config_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def resolve_model_path(
    config: dict[str, Any],
    config_path: str | Path,
    override: str | Path | None = None,
    model_name: str = 'edsr',
) -> Path:
    if model_name == 'swinir':
        default_key = 'swinir_model_path'
    elif model_name == 'hat':
        default_key = 'hat_model_path'
    else:
        default_key = 'model_path'
    raw = Path(override).expanduser() if override else Path(str(config.get(default_key, config['model_path']))).expanduser()
    if not raw.is_absolute():
        raw = Path(config_path).resolve().parent / raw
    path = raw.resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f'{model_name.upper()} model not found: {path}. Put the weight in the local models folder '
            'or choose it in the GUI/config.json.'
        )
    return path


def parse_target_size(value: str | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(value, (tuple, list)) and len(value) == 2:
        width, height = int(value[0]), int(value[1])
    elif isinstance(value, str):
        normalized = value.lower().replace(' ', '').replace('*', 'x').replace('×', 'x')
        parts = normalized.split('x')
        if len(parts) != 2:
            raise ValueError(f'Invalid target size: {value!r}; expected WIDTHxHEIGHT')
        width, height = int(parts[0]), int(parts[1])
    else:
        raise ValueError(f'Invalid target size: {value!r}')
    if width <= 0 or height <= 0:
        raise ValueError('Target width and height must be positive')
    return width, height


def read_image(path: str | Path) -> np.ndarray:
    image_path = Path(path)
    data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f'Cannot read image: {image_path}')
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.integer):
            max_value = np.iinfo(image.dtype).max
            image = np.clip(image.astype(np.float32) * (255.0 / max_value), 0, 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def write_image(path: str | Path, image: np.ndarray, png_compression: int = 6) -> int:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extension = output_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f'Unsupported output extension: {extension}')
    params: list[int] = []
    if extension == '.png':
        params = [cv2.IMWRITE_PNG_COMPRESSION, int(np.clip(png_compression, 0, 9))]
    elif extension in {'.jpg', '.jpeg'}:
        params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    success, encoded = cv2.imencode(extension, image, params)
    if not success:
        raise OSError(f'Failed to encode image: {output_path}')
    encoded.tofile(str(output_path))
    return output_path.stat().st_size


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def list_images(path: str | Path) -> list[Path]:
    root = Path(path)
    if root.is_file():
        if root.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f'Unsupported input file: {root}')
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f'Input does not exist: {root}')

    def sort_key(item: Path):
        return (0, int(item.stem)) if item.stem.isdigit() else (1, item.name.casefold())

    return sorted(
        [item for item in root.iterdir() if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS],
        key=sort_key,
    )


def unique_output_path(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.exists():
        return candidate
    for index in range(1, 10000):
        numbered = candidate.with_name(f'{candidate.stem}_{index}{candidate.suffix}')
        if not numbered.exists():
            return numbered
    raise FileExistsError(f'Could not create a unique output name for: {candidate}')


def _resize_interpolation(name: str, shrinking: bool) -> int:
    normalized = name.lower()
    if normalized == 'area':
        return cv2.INTER_AREA if shrinking else cv2.INTER_LANCZOS4
    if normalized in {'lanczos', 'lanczos4'}:
        return cv2.INTER_LANCZOS4
    if normalized == 'cubic':
        return cv2.INTER_CUBIC
    raise ValueError(f'Unsupported resize algorithm: {name}')


def resize_to_target(
    image: np.ndarray,
    target_size: tuple[int, int],
    strategy: str,
    interpolation: int,
    pad_value: int | tuple[int, ...] = 255,
) -> np.ndarray:
    target_w, target_h = target_size
    source_h, source_w = image.shape[:2]
    if strategy == 'stretch':
        return cv2.resize(image, (target_w, target_h), interpolation=interpolation)
    if strategy != 'pad':
        raise ValueError(f'Unsupported ratio strategy: {strategy}')
    scale = min(target_w / source_w, target_h / source_h)
    resized_w = max(1, int(round(source_w * scale)))
    resized_h = max(1, int(round(source_h * scale)))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=interpolation)
    if image.ndim == 2:
        canvas = np.full((target_h, target_w), pad_value, dtype=image.dtype)
    else:
        channels = image.shape[2]
        fill = pad_value if isinstance(pad_value, tuple) else tuple([pad_value] * channels)
        canvas = np.full((target_h, target_w, channels), fill, dtype=image.dtype)
    offset_x = (target_w - resized_w) // 2
    offset_y = (target_h - resized_h) // 2
    canvas[offset_y : offset_y + resized_h, offset_x : offset_x + resized_w] = resized
    return canvas


def apply_luminance_anti_halo(base: np.ndarray, enhanced: np.ndarray, amount: float = 0.35) -> np.ndarray:
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount == 0:
        return enhanced
    base_ycc = cv2.cvtColor(base, cv2.COLOR_BGR2YCrCb)
    enhanced_ycc = cv2.cvtColor(enhanced, cv2.COLOR_BGR2YCrCb)
    base_y = base_ycc[:, :, 0]
    enhanced_y = enhanced_ycc[:, :, 0]
    kernel = np.ones((3, 3), dtype=np.uint8)
    local_min = cv2.erode(base_y, kernel).astype(np.int16) - 2
    local_max = cv2.dilate(base_y, kernel).astype(np.int16) + 2
    clipped = np.clip(enhanced_y.astype(np.int16), local_min, local_max).astype(np.uint8)
    enhanced_ycc[:, :, 0] = cv2.addWeighted(enhanced_y, 1.0 - amount, clipped, amount, 0)
    output = cv2.cvtColor(enhanced_ycc, cv2.COLOR_YCrCb2BGR)
    flat_white = np.all(base >= 252, axis=2)
    output[flat_white] = base[flat_white]
    return output


def apply_unsharp_mask(image: np.ndarray, amount: float = 0.5, radius: float = 2.0) -> np.ndarray:
    """Apply unsharp mask sharpening on luminance channel only (no color shift)."""
    amount = float(np.clip(amount, 0.0, 2.0))
    if amount == 0:
        return image
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0].astype(np.float32)
    y_blur = cv2.GaussianBlur(y, (0, 0), radius)
    y_sharp = np.clip(y * (1.0 + amount) - y_blur * amount, 0, 255).astype(np.uint8)
    ycc[:, :, 0] = y_sharp
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def remove_near_white_background(image: np.ndarray) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] not in {3, 4}:
        raise ValueError('Background removal expects BGR or BGRA image')
    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA) if image.shape[2] == 3 else image.copy()
    white_mask = cv2.inRange(rgba[:, :, :3], np.array([200, 200, 200]), np.array([255, 255, 255]))
    rgba[white_mask > 0, 3] = 0
    rgba[:, :, 3] = cv2.GaussianBlur(rgba[:, :, 3], (3, 3), 0)
    return rgba


class EDSREngine:
    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = 'auto',
        use_fp16: bool = False,
        config_path: str | Path | None = None,
        model_name: str = 'edsr',
    ):
        self.config, self.config_path = load_config(config_path)
        self.model_name = model_name.lower()
        self.model_path = resolve_model_path(self.config, self.config_path, model_path, self.model_name)
        self.device = self._resolve_device(device)
        # SwinIR (Transformer) 不支持 FP16，强制 FP32
        self.use_fp16 = bool(use_fp16 and self.device.type == 'cuda' and self.model_name not in ('swinir', 'hat'))

        if self.model_name == 'swinir':
            self.model = build_swinir_classical_x4().to(self.device)
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and 'params' in ckpt:
                self.model.load_state_dict(ckpt['params'], strict=True)
            elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
                self.model.load_state_dict(ckpt['state_dict'], strict=True)
            else:
                self.model.load_state_dict(ckpt, strict=True)
            self.swinir_tile = int(self.config.get('swinir_tile', 256))
            self.swinir_tile_overlap = int(self.config.get('swinir_tile_overlap', 32))
            self.swinir_window_size = 8
        elif self.model_name == 'hat':
            self.model = build_hat_classical_x4().to(self.device)
            ckpt = torch.load(self.model_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and 'params_ema' in ckpt:
                self.model.load_state_dict(ckpt['params_ema'], strict=True)
            elif isinstance(ckpt, dict) and 'params' in ckpt:
                self.model.load_state_dict(ckpt['params'], strict=True)
            elif isinstance(ckpt, dict) and 'state_dict' in ckpt:
                self.model.load_state_dict(ckpt['state_dict'], strict=True)
            else:
                self.model.load_state_dict(ckpt, strict=True)
            self.hat_tile = int(self.config.get('hat_tile', 256))
            self.hat_tile_overlap = int(self.config.get('hat_tile_overlap', 32))
            self.hat_window_size = 16
        else:
            self.model = EDSROfficial(16, 64, MODEL_SCALE).to(self.device)
            state = torch.load(self.model_path, map_location=self.device, weights_only=True)
            if isinstance(state, dict) and 'state_dict' in state:
                state = state['state_dict']
            if isinstance(state, dict) and any(str(key).startswith('module.') for key in state):
                state = {str(key).removeprefix('module.'): value for key, value in state.items()}
            self.model.load_state_dict(state)

        self.model.eval()
        if self.use_fp16:
            self.model.half()
        self.model_hash = sha256_file(self.model_path)

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        normalized = device.lower()
        if normalized == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        selected = torch.device(normalized)
        if selected.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is not available')
        return selected

    @property
    def device_name(self) -> str:
        if self.device.type == 'cuda':
            return torch.cuda.get_device_name(self.device)
        return 'CPU'

    def _infer_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        rgb = np.ascontiguousarray(tile_bgr[:, :, ::-1])
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor.half() if self.use_fp16 else tensor.float()
        with torch.inference_mode():
            sr = self.model(tensor).clamp_(0, 255)
        output = sr.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        return np.clip(np.rint(output), 0, 255).astype(np.uint8)[:, :, ::-1]

    def _infer_swinir_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        """SwinIR tile inference: input [0,255] BGR → output [0,255] BGR.
        SwinIR expects float32 [0,1] RGB input and outputs [0,1] RGB."""
        rgb = np.ascontiguousarray(tile_bgr[:, :, ::-1]).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor.half() if self.use_fp16 else tensor.float()
        with torch.inference_mode():
            sr = self.model(tensor)
        output = sr.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        output = np.clip(output * 255.0, 0, 255)
        return np.rint(output).astype(np.uint8)[:, :, ::-1]

    def _infer_hat_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        """HAT tile inference: input [0,255] BGR → output [0,255] BGR.
        HAT expects float32 [0,1] RGB input and outputs [0,1] RGB."""
        rgb = np.ascontiguousarray(tile_bgr[:, :, ::-1]).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor.half() if self.use_fp16 else tensor.float()
        with torch.inference_mode():
            sr = self.model(tensor)
        output = sr.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        output = np.clip(output * 255.0, 0, 255)
        return np.rint(output).astype(np.uint8)[:, :, ::-1]

    def _upscale_swinir(
        self,
        image: np.ndarray,
        tile_size: int = 256,
        tile_overlap: int = 32,
        progress: ProgressCallback | None = None,
    ) -> np.ndarray:
        """Tile-based SwinIR inference with weighted-average blending."""
        height, width = image.shape[:2]
        scale = MODEL_SCALE
        window_size = self.swinir_window_size
        tile = min(tile_size, height, width)
        assert tile % window_size == 0, f'tile size must be a multiple of window_size ({window_size})'

        stride = tile - tile_overlap
        h_idx_list = list(range(0, height - tile, stride)) + [height - tile]
        w_idx_list = list(range(0, width - tile, stride)) + [width - tile]

        output = torch.zeros(1, 3, height * scale, width * scale, device=self.device,
                             dtype=torch.float16 if self.use_fp16 else torch.float32)
        weight = torch.zeros_like(output)
        total_tiles = len(h_idx_list) * len(w_idx_list)
        tile_idx = 0

        with torch.inference_mode():
            for h_idx in h_idx_list:
                for w_idx in w_idx_list:
                    tile_bgr = image[h_idx:h_idx + tile, w_idx:w_idx + tile]
                    rgb = np.ascontiguousarray(tile_bgr[:, :, ::-1]).astype(np.float32) / 255.0
                    inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
                    inp = inp.half() if self.use_fp16 else inp.float()

                    out_patch = self.model(inp)

                    h_out = h_idx * scale
                    w_out = w_idx * scale
                    ph, pw = out_patch.shape[2], out_patch.shape[3]
                    output[:, :, h_out:h_out + ph, w_out:w_out + pw].add_(out_patch)
                    weight[:, :, h_out:h_out + ph, w_out:w_out + pw].add_(1.0)

                    tile_idx += 1
                    if progress:
                        progress(tile_idx, total_tiles, f'swinir tile {tile_idx}/{total_tiles}')

        output = output.div_(weight.clamp(min=1e-8))
        result = output.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        result = np.clip(result * 255.0, 0, 255)
        return np.rint(result).astype(np.uint8)[:, :, ::-1]

    def _upscale_hat(
        self,
        image: np.ndarray,
        tile_size: int = 256,
        tile_overlap: int = 32,
        progress: ProgressCallback | None = None,
    ) -> np.ndarray:
        """Tile-based HAT inference with weighted-average blending."""
        height, width = image.shape[:2]
        scale = MODEL_SCALE
        window_size = self.hat_window_size
        tile = min(tile_size, height, width)
        assert tile % window_size == 0, f'tile size must be a multiple of window_size ({window_size})'

        stride = tile - tile_overlap
        h_idx_list = list(range(0, height - tile, stride)) + [height - tile]
        w_idx_list = list(range(0, width - tile, stride)) + [width - tile]

        output = torch.zeros(1, 3, height * scale, width * scale, device=self.device,
                             dtype=torch.float16 if self.use_fp16 else torch.float32)
        weight = torch.zeros_like(output)
        total_tiles = len(h_idx_list) * len(w_idx_list)
        tile_idx = 0

        with torch.inference_mode():
            for h_idx in h_idx_list:
                for w_idx in w_idx_list:
                    tile_bgr = image[h_idx:h_idx + tile, w_idx:w_idx + tile]
                    rgb = np.ascontiguousarray(tile_bgr[:, :, ::-1]).astype(np.float32) / 255.0
                    inp = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
                    inp = inp.half() if self.use_fp16 else inp.float()

                    out_patch = self.model(inp)

                    h_out = h_idx * scale
                    w_out = w_idx * scale
                    ph, pw = out_patch.shape[2], out_patch.shape[3]
                    output[:, :, h_out:h_out + ph, w_out:w_out + pw].add_(out_patch)
                    weight[:, :, h_out:h_out + ph, w_out:w_out + pw].add_(1.0)

                    tile_idx += 1
                    if progress:
                        progress(tile_idx, total_tiles, f'hat tile {tile_idx}/{total_tiles}')

        output = output.div_(weight.clamp(min=1e-8))
        result = output.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        result = np.clip(result * 255.0, 0, 255)
        return np.rint(result).astype(np.uint8)[:, :, ::-1]

    @staticmethod
    def _core_boxes(width: int, height: int, core: int) -> Iterable[tuple[int, int, int, int]]:
        for y0 in range(0, height, core):
            for x0 in range(0, width, core):
                yield x0, y0, min(x0 + core, width), min(y0 + core, height)

    def _run_context_tiles(
        self,
        image: np.ndarray,
        tile_core: int,
        tile_context: int,
        progress: ProgressCallback | None,
    ) -> np.ndarray:
        height, width = image.shape[:2]
        output = np.empty((height * MODEL_SCALE, width * MODEL_SCALE, 3), dtype=np.uint8)
        boxes = list(self._core_boxes(width, height, tile_core))
        total = len(boxes)
        for index, (x0, y0, x1, y1) in enumerate(boxes, start=1):
            expanded_x0 = max(0, x0 - tile_context)
            expanded_y0 = max(0, y0 - tile_context)
            expanded_x1 = min(width, x1 + tile_context)
            expanded_y1 = min(height, y1 + tile_context)
            expanded = image[expanded_y0:expanded_y1, expanded_x0:expanded_x1]
            sr_expanded = self._infer_tile(expanded)
            crop_x0 = (x0 - expanded_x0) * MODEL_SCALE
            crop_y0 = (y0 - expanded_y0) * MODEL_SCALE
            crop_x1 = crop_x0 + (x1 - x0) * MODEL_SCALE
            crop_y1 = crop_y0 + (y1 - y0) * MODEL_SCALE
            sr_core = sr_expanded[crop_y0:crop_y1, crop_x0:crop_x1]
            output[
                y0 * MODEL_SCALE : y1 * MODEL_SCALE,
                x0 * MODEL_SCALE : x1 * MODEL_SCALE,
            ] = sr_core
            if progress:
                progress(index, total, f'tile {index}/{total}')
        return output

    def legacy_upscale_4x(
        self,
        image: np.ndarray,
        tile_size: int = 512,
        overlap: int = 32,
        progress: ProgressCallback | None = None,
    ) -> np.ndarray:
        '''Reproduce the v1 overwrite tiling for benchmark comparison only.'''
        height, width = image.shape[:2]
        output = np.zeros((height * MODEL_SCALE, width * MODEL_SCALE, 3), dtype=np.uint8)
        step = tile_size - overlap
        boxes = [
            (x, y, min(x + tile_size, width), min(y + tile_size, height))
            for y in range(0, height, step)
            for x in range(0, width, step)
        ]
        for index, (x0, y0, x1, y1) in enumerate(boxes, start=1):
            sr_tile = self._infer_tile(image[y0:y1, x0:x1])
            output[
                y0 * MODEL_SCALE : y0 * MODEL_SCALE + sr_tile.shape[0],
                x0 * MODEL_SCALE : x0 * MODEL_SCALE + sr_tile.shape[1],
            ] = sr_tile
            if progress:
                progress(index, len(boxes), f'legacy tile {index}/{len(boxes)}')
        return output

    def upscale_4x(
        self,
        image: np.ndarray,
        tile_core: int = 384,
        tile_context: int = 48,
        progress: ProgressCallback | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('Input must be an 8-bit BGR image')
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()

        if self.model_name == 'swinir':
            swinir_tile = self.swinir_tile
            swinir_overlap = self.swinir_tile_overlap
            while True:
                try:
                    output = self._upscale_swinir(image, swinir_tile, swinir_overlap, progress)
                    break
                except torch.OutOfMemoryError:
                    if self.device.type != 'cuda' or swinir_tile <= 128:
                        raise
                    torch.cuda.empty_cache()
                    swinir_tile = max(128, swinir_tile // 2)
                    # Ensure tile is multiple of window_size
                    swinir_tile = (swinir_tile // self.swinir_window_size) * self.swinir_window_size
                    if progress:
                        progress(0, 0, f'CUDA OOM; retrying with swinir tile {swinir_tile}')
            tile_info = {
                'swinir_tile': swinir_tile,
                'swinir_tile_overlap': swinir_overlap,
            }
        elif self.model_name == 'hat':
            hat_tile = self.hat_tile
            hat_overlap = self.hat_tile_overlap
            while True:
                try:
                    output = self._upscale_hat(image, hat_tile, hat_overlap, progress)
                    break
                except torch.OutOfMemoryError:
                    if self.device.type != 'cuda' or hat_tile <= 128:
                        raise
                    torch.cuda.empty_cache()
                    hat_tile = max(128, hat_tile // 2)
                    # Ensure tile is multiple of window_size (16)
                    hat_tile = (hat_tile // self.hat_window_size) * self.hat_window_size
                    if progress:
                        progress(0, 0, f'CUDA OOM; retrying with hat tile {hat_tile}')
            tile_info = {
                'hat_tile': hat_tile,
                'hat_tile_overlap': hat_overlap,
            }
        else:
            if tile_core < 64:
                raise ValueError('tile_core must be at least 64')
            if tile_context < 0:
                raise ValueError('tile_context cannot be negative')
            active_core = int(tile_core)
            while True:
                try:
                    output = self._run_context_tiles(image, active_core, int(tile_context), progress)
                    break
                except torch.OutOfMemoryError:
                    if self.device.type != 'cuda' or active_core <= 96:
                        raise
                    torch.cuda.empty_cache()
                    active_core = max(96, active_core // 2)
                    if progress:
                        progress(0, 0, f'CUDA OOM; retrying with tile core {active_core}')
            tile_info = {
                'tile_core_requested': int(tile_core),
                'tile_core_used': active_core,
                'tile_context': int(tile_context),
                'tile_count': math.ceil(image.shape[1] / active_core) * math.ceil(image.shape[0] / active_core),
            }

        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            peak_memory_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
        else:
            peak_memory_mb = 0.0
        elapsed = time.perf_counter() - start
        return output, {
            'inference_seconds': round(elapsed, 4),
            'peak_memory_mb': round(peak_memory_mb, 2),
            'model_name': self.model_name,
            **tile_info,
        }

    def build_ppt_output(
        self,
        original_bgr: np.ndarray,
        sr_bgr: np.ndarray,
        target_size: tuple[int, int] = (3840, 2160),
        strength: float = 0.70,
        ratio_strategy: str = 'stretch',
        downscale: str = 'lanczos',
        anti_halo: bool = True,
        anti_halo_amount: float = 0.35,
    ) -> np.ndarray:
        target_size = parse_target_size(target_size)
        strength = float(np.clip(strength, 0.0, 1.0))
        target_w, target_h = target_size
        base_interpolation = _resize_interpolation('lanczos', target_w < original_bgr.shape[1])
        sr_interpolation = _resize_interpolation(
            downscale,
            target_w < sr_bgr.shape[1] or target_h < sr_bgr.shape[0],
        )
        base = resize_to_target(original_bgr, target_size, ratio_strategy, base_interpolation, 255)
        enhanced = resize_to_target(sr_bgr, target_size, ratio_strategy, sr_interpolation, 255)
        blended = cv2.addWeighted(base, 1.0 - strength, enhanced, strength, 0)
        if anti_halo:
            blended = apply_luminance_anti_halo(base, blended, anti_halo_amount)
        return blended

    def process_array(
        self,
        image: np.ndarray,
        mode: str = 'ppt',
        target_size: tuple[int, int] | str = (3840, 2160),
        tile_core: int = 384,
        tile_context: int = 48,
        strength: float = 0.70,
        ratio_strategy: str = 'stretch',
        downscale: str = 'lanczos',
        anti_halo: bool = True,
        anti_halo_amount: float = 0.35,
        remove_background: bool = False,
        sharpen: float = 0.0,
        progress: ProgressCallback | None = None,
    ) -> ProcessResult:
        normalized_mode = mode.lower()
        if normalized_mode not in {'ppt', 'photo', 'raw'}:
            raise ValueError(f'Unsupported mode: {mode}')
        input_h, input_w = image.shape[:2]
        alpha = image[:, :, 3] if image.ndim == 3 and image.shape[2] == 4 else None
        bgr = image[:, :, :3]
        if alpha is not None:
            alpha_float = alpha[:, :, None].astype(np.float32) / 255.0
            bgr = np.clip(
                bgr.astype(np.float32) * alpha_float + 255.0 * (1.0 - alpha_float),
                0,
                255,
            ).astype(np.uint8)

        sr, inference = self.upscale_4x(bgr, tile_core, tile_context, progress)

        # Post-processing sharpening (unsharp mask)
        if sharpen > 0:
            sr = apply_unsharp_mask(sr, sharpen)

        if normalized_mode == 'ppt':
            final_size = parse_target_size(target_size)
            output = self.build_ppt_output(
                bgr,
                sr,
                final_size,
                strength,
                ratio_strategy,
                downscale,
                anti_halo,
                anti_halo_amount,
            )
        else:
            final_size = (sr.shape[1], sr.shape[0])
            output = sr

        if alpha is not None:
            if normalized_mode == 'ppt':
                alpha_interpolation = _resize_interpolation(downscale, final_size[0] < input_w)
                alpha_out = resize_to_target(alpha, final_size, ratio_strategy, alpha_interpolation, 0)
            else:
                alpha_out = cv2.resize(alpha, final_size, interpolation=cv2.INTER_LANCZOS4)
            output = np.dstack([output, alpha_out])
        if remove_background:
            output = remove_near_white_background(output)

        metadata = {
            'mode': normalized_mode,
            'model_name': self.model_name,
            'input_size': [input_w, input_h],
            'sr_size': [sr.shape[1], sr.shape[0]],
            'edsr_size': [sr.shape[1], sr.shape[0]],
            'output_size': [output.shape[1], output.shape[0]],
            'strength': round(float(strength), 4),
            'ratio_strategy': ratio_strategy,
            'downscale': downscale,
            'anti_halo': bool(anti_halo),
            'anti_halo_amount': round(float(anti_halo_amount), 4),
            'alpha_preserved': alpha is not None,
            'remove_background': bool(remove_background),
            'sharpen': round(float(sharpen), 2),
            'device': str(self.device),
            'device_name': self.device_name,
            'fp16': self.use_fp16,
            'model_path': str(self.model_path),
            'model_sha256': self.model_hash,
            **inference,
        }
        return ProcessResult(output, metadata)

    def process_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        source = Path(input_path).resolve()
        destination = Path(output_path).resolve()
        if source == destination:
            raise ValueError('Output path must not overwrite the input image')
        image = read_image(source)
        result = self.process_array(image, **kwargs)
        output_bytes = write_image(destination, result.image)
        return {
            'input': str(source),
            'output': str(destination),
            'input_bytes': source.stat().st_size,
            'output_bytes': output_bytes,
            **result.metadata,
        }
