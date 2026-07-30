'''Measure periodic tile-boundary discontinuities in rendered images.'''

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edsr_engine import read_image, write_image


def mapped_boundaries(input_length: int, output_length: int, step: int) -> list[int]:
    return [
        int(round(position * output_length / input_length))
        for position in range(step, input_length, step)
    ]


def boundary_record(gray: np.ndarray, axis: str, position: int, radius: int = 12) -> dict:
    if axis == 'vertical':
        gradients = np.mean(np.abs(np.diff(gray.astype(np.float32), axis=1)), axis=0)
    elif axis == 'horizontal':
        gradients = np.mean(np.abs(np.diff(gray.astype(np.float32), axis=0)), axis=1)
    else:
        raise ValueError(f'Unknown axis: {axis}')
    gradient_index = position - 1
    if gradient_index < 1 or gradient_index >= len(gradients) - 1:
        raise ValueError(f'Boundary is outside measurable range: {position}')
    start = max(0, gradient_index - radius)
    stop = min(len(gradients), gradient_index + radius + 1)
    neighborhood = gradients[start:stop]
    local_index = gradient_index - start
    reference = np.delete(neighborhood, local_index)
    baseline = float(np.median(reference)) if reference.size else 0.0
    jump = float(gradients[gradient_index])
    ratio = (jump + 1e-6) / (baseline + 1e-6)
    return {
        'axis': axis,
        'position': int(position),
        'jump': round(jump, 6),
        'local_median': round(baseline, 6),
        'ratio': round(ratio, 6),
    }


def measure_seams(
    image: np.ndarray,
    input_size: tuple[int, int],
    tile_step: int,
    radius: int = 12,
) -> dict:
    bgr = image[:, :, :3]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    output_h, output_w = gray.shape
    input_w, input_h = input_size
    records = []
    for position in mapped_boundaries(input_w, output_w, tile_step):
        records.append(boundary_record(gray, 'vertical', position, radius))
    for position in mapped_boundaries(input_h, output_h, tile_step):
        records.append(boundary_record(gray, 'horizontal', position, radius))
    ratios = np.array([record['ratio'] for record in records], dtype=np.float64)
    worst = max(records, key=lambda record: record['ratio']) if records else None
    return {
        'input_size': [input_w, input_h],
        'output_size': [output_w, output_h],
        'tile_step': int(tile_step),
        'boundary_count': len(records),
        'mean_ratio': round(float(np.mean(ratios)), 6) if ratios.size else 0.0,
        'p95_ratio': round(float(np.percentile(ratios, 95)), 6) if ratios.size else 0.0,
        'max_ratio': round(float(np.max(ratios)), 6) if ratios.size else 0.0,
        'worst': worst,
        'boundaries': records,
    }


def measure_seam_artifacts(
    image: np.ndarray,
    reference: np.ndarray,
    input_size: tuple[int, int],
    tile_step: int,
    radius: int = 12,
) -> dict:
    measured = measure_seams(image, input_size, tile_step, radius)
    baseline = measure_seams(reference, input_size, tile_step, radius)
    adjusted_records = []
    for record, baseline_record in zip(measured['boundaries'], baseline['boundaries']):
        reference_ratio = float(baseline_record['ratio'])
        adjusted_ratio = float(record['ratio']) / max(1.0, reference_ratio)
        adjusted_ratio = max(1.0, adjusted_ratio)
        adjusted = dict(record)
        adjusted['reference_ratio'] = round(reference_ratio, 6)
        adjusted['artifact_ratio'] = round(adjusted_ratio, 6)
        adjusted_records.append(adjusted)
    values = np.array([record['artifact_ratio'] for record in adjusted_records], dtype=np.float64)
    worst = max(adjusted_records, key=lambda record: record['artifact_ratio']) if adjusted_records else None
    measured['artifact_adjusted'] = {
        'mean_ratio': round(float(np.mean(values)), 6) if values.size else 0.0,
        'mean_excess': round(float(np.mean(values - 1.0)), 6) if values.size else 0.0,
        'p95_ratio': round(float(np.percentile(values, 95)), 6) if values.size else 0.0,
        'max_ratio': round(float(np.max(values)), 6) if values.size else 0.0,
        'worst': worst,
    }
    measured['boundaries'] = adjusted_records
    return measured


def boundary_crop(image: np.ndarray, record: dict, half_width: int = 80) -> np.ndarray:
    height, width = image.shape[:2]
    position = int(record['position'])
    if record['axis'] == 'vertical':
        x0 = max(0, position - half_width)
        x1 = min(width, position + half_width)
        return image[:, x0:x1]
    y0 = max(0, position - half_width)
    y1 = min(height, position + half_width)
    return image[y0:y1, :]


def main() -> int:
    parser = argparse.ArgumentParser(description='Measure EDSR tile seam ratios')
    parser.add_argument('image')
    parser.add_argument('--input-size', default='1672x941')
    parser.add_argument('--step', type=int, default=384)
    parser.add_argument('--json-out')
    parser.add_argument('--crop-out')
    args = parser.parse_args()
    input_w, input_h = [int(part) for part in args.input_size.lower().split('x')]
    image = read_image(args.image)
    result = measure_seams(image, (input_w, input_h), args.step)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + '\n', encoding='utf-8')
    if args.crop_out and result['worst']:
        write_image(args.crop_out, boundary_crop(image, result['worst']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
