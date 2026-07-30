'''Benchmark legacy EDSR output against the V2 PPT pipeline.'''

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edsr_engine import EDSREngine, list_images, read_image, resize_to_target, write_image
from seam_metric import boundary_crop, measure_seam_artifacts


FOCUS_PAGES = {'1', '8', '17', '30'}
TARGET = (3840, 2160)


def laplacian_variance(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def roundtrip_psnr(original: np.ndarray, enhanced: np.ndarray) -> float:
    restored = cv2.resize(enhanced[:, :, :3], (original.shape[1], original.shape[0]), interpolation=cv2.INTER_AREA)
    return float(cv2.PSNR(original[:, :, :3], restored))


def flat_region_delta(base: np.ndarray, enhanced: np.ndarray) -> float:
    base_gray = cv2.cvtColor(base[:, :, :3], cv2.COLOR_BGR2GRAY)
    enhanced_gray = cv2.cvtColor(enhanced[:, :, :3], cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(base_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(base_gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    mask = gradient < 3.0
    if not np.any(mask):
        return 0.0
    delta = np.abs(enhanced_gray.astype(np.float32) - base_gray.astype(np.float32))
    return float(np.mean(delta[mask]))


def variant_metrics(original: np.ndarray, base: np.ndarray, image: np.ndarray) -> dict:
    return {
        'laplacian_variance': round(laplacian_variance(image), 6),
        'roundtrip_psnr_db': round(roundtrip_psnr(original, image), 6),
        'flat_region_delta': round(flat_region_delta(base, image), 6),
    }


def resize_baseline(image: np.ndarray, target: tuple[int, int] = TARGET) -> np.ndarray:
    return resize_to_target(image[:, :, :3], target, 'stretch', cv2.INTER_LANCZOS4, 255)


def comparison_sheet(variants: dict[str, np.ndarray]) -> np.ndarray:
    names = list(variants)
    sample = variants[names[0]]
    height, width = sample.shape[:2]
    regions = [
        (0, 0, width, int(height * 0.23)),
        (0, int(height * 0.17), width, int(height * 0.62)),
        (0, int(height * 0.55), width, height),
    ]
    cell_w, cell_h, label_h = 700, 250, 30
    sheet = np.full((len(names) * (cell_h + label_h), len(regions) * cell_w, 3), 245, dtype=np.uint8)
    for row, name in enumerate(names):
        image = variants[name]
        y = row * (cell_h + label_h)
        cv2.putText(sheet, name, (12, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 1, cv2.LINE_AA)
        for column, (x0, y0, x1, y1) in enumerate(regions):
            crop = image[y0:y1, x0:x1]
            resized = cv2.resize(crop, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            x = column * cell_w
            sheet[y + label_h : y + label_h + cell_h, x : x + cell_w] = resized
    return sheet


def aggregate_ratio(records: list[dict], key: str = 'ratio') -> dict:
    values = np.array([item[key] for item in records], dtype=np.float64)
    if not values.size:
        return {'mean': 0.0, 'p95': 0.0, 'max': 0.0}
    return {
        'mean': round(float(np.mean(values)), 6),
        'p95': round(float(np.percentile(values, 95)), 6),
        'max': round(float(np.max(values)), 6),
    }


def write_progress(output_dir: Path, rows: list[dict], failures: list[dict]) -> None:
    payload = {'completed': len(rows), 'failures': failures, 'pages': rows}
    (output_dir / 'progress.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def parse_pages(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {part.strip() for part in value.split(',') if part.strip()}


def main() -> int:
    parser = argparse.ArgumentParser(description='Benchmark EDSR V2 PPT mode')
    parser.add_argument('--original-dir', required=True)
    parser.add_argument('--legacy-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--pages', help='Comma-separated page stems; default is all')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--model')
    args = parser.parse_args()

    original_dir = Path(args.original_dir).expanduser().resolve()
    legacy_dir = Path(args.legacy_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    for protected in (original_dir, legacy_dir):
        if output_dir == protected or protected in output_dir.parents:
            raise ValueError(f'Output directory must not be inside protected input directory: {protected}')
    output_dir.mkdir(parents=True, exist_ok=True)
    balanced_dir = output_dir / 'balanced_all'
    balanced_dir.mkdir(parents=True, exist_ok=True)

    selected_pages = parse_pages(args.pages)
    originals = list_images(original_dir)
    if selected_pages is not None:
        originals = [item for item in originals if item.stem in selected_pages]
    if not originals:
        raise ValueError('No benchmark input images selected')

    engine = EDSREngine(model_path=args.model, device=args.device, use_fp16=args.fp16)
    rows: list[dict] = []
    failures: list[dict] = []
    old_boundary_records: list[dict] = []
    new_boundary_records: list[dict] = []
    new_old_coordinate_records: list[dict] = []
    total_started = time.perf_counter()

    for index, source in enumerate(originals, start=1):
        page_started = time.perf_counter()
        print(f'[{index}/{len(originals)}] page {source.stem}', flush=True)
        try:
            original = read_image(source)[:, :, :3]
            legacy_path = legacy_dir / f'{source.stem}_EDSR_4x.png'
            if not legacy_path.exists():
                raise FileNotFoundError(f'Legacy image not found: {legacy_path}')
            legacy_raw = read_image(legacy_path)[:, :, :3]
            base = resize_baseline(original)
            legacy_4k = cv2.resize(legacy_raw, TARGET, interpolation=cv2.INTER_AREA)
            sr, inference = engine.upscale_4x(original, tile_core=384, tile_context=48)
            balanced_area = engine.build_ppt_output(
                original,
                sr,
                TARGET,
                strength=0.70,
                ratio_strategy='stretch',
                downscale='area',
                anti_halo=True,
            )
            balanced_lanczos = engine.build_ppt_output(
                original,
                sr,
                TARGET,
                strength=0.70,
                ratio_strategy='stretch',
                downscale='lanczos',
                anti_halo=True,
            )
            text_area = engine.build_ppt_output(
                original,
                sr,
                TARGET,
                strength=0.55,
                ratio_strategy='stretch',
                downscale='area',
                anti_halo=True,
            )

            balanced_path = balanced_dir / f'{source.stem}.png'
            balanced_bytes = write_image(balanced_path, balanced_lanczos)
            old_seams = measure_seam_artifacts(legacy_4k, base, (original.shape[1], original.shape[0]), 480)
            new_seams = measure_seam_artifacts(balanced_lanczos, base, (original.shape[1], original.shape[0]), 384)
            new_at_old = measure_seam_artifacts(balanced_lanczos, base, (original.shape[1], original.shape[0]), 480)
            old_boundary_records.extend(old_seams['boundaries'])
            new_boundary_records.extend(new_seams['boundaries'])
            new_old_coordinate_records.extend(new_at_old['boundaries'])

            row = {
                'page': source.stem,
                'input': str(source),
                'legacy': str(legacy_path),
                'balanced_output': str(balanced_path),
                'input_bytes': source.stat().st_size,
                'legacy_bytes': legacy_path.stat().st_size,
                'balanced_bytes': balanced_bytes,
                'inference': inference,
                'metrics': {
                    'baseline': variant_metrics(original, base, base),
                    'legacy_4k': variant_metrics(original, base, legacy_4k),
                    'balanced_area': variant_metrics(original, base, balanced_area),
                    'balanced_lanczos': variant_metrics(original, base, balanced_lanczos),
                    'text_area': variant_metrics(original, base, text_area),
                },
                'seams': {
                    'legacy_step480': {
                        'raw': {key: old_seams[key] for key in ('mean_ratio', 'p95_ratio', 'max_ratio', 'worst')},
                        'artifact_adjusted': old_seams['artifact_adjusted'],
                    },
                    'new_step384': {
                        'raw': {key: new_seams[key] for key in ('mean_ratio', 'p95_ratio', 'max_ratio', 'worst')},
                        'artifact_adjusted': new_seams['artifact_adjusted'],
                    },
                    'new_at_old_step480': {
                        'raw': {key: new_at_old[key] for key in ('mean_ratio', 'p95_ratio', 'max_ratio', 'worst')},
                        'artifact_adjusted': new_at_old['artifact_adjusted'],
                    },
                },
                'total_seconds': round(time.perf_counter() - page_started, 4),
            }
            rows.append(row)

            if source.stem in FOCUS_PAGES:
                page_dir = output_dir / f'page{int(source.stem):02d}'
                page_dir.mkdir(parents=True, exist_ok=True)
                variants = {
                    'baseline': base,
                    'legacy_4k': legacy_4k,
                    'v2_balanced_default': balanced_lanczos,
                    'v2_text_area': text_area,
                }
                for name, image in variants.items():
                    write_image(page_dir / f'{name}.png', image)
                write_image(page_dir / 'v2_balanced_lanczos.png', balanced_lanczos)
                write_image(page_dir / 'comparison_sheet.png', comparison_sheet(variants))
                if old_seams['artifact_adjusted']['worst']:
                    write_image(
                        page_dir / 'legacy_worst_seam.png',
                        boundary_crop(legacy_4k, old_seams['artifact_adjusted']['worst']),
                    )
                if new_seams['artifact_adjusted']['worst']:
                    write_image(
                        page_dir / 'v2_worst_seam.png',
                        boundary_crop(balanced_lanczos, new_seams['artifact_adjusted']['worst']),
                    )

            write_progress(output_dir, rows, failures)
            del original, legacy_raw, base, legacy_4k, sr, balanced_area, balanced_lanczos, text_area
            gc.collect()
        except Exception as exc:
            failure = {'page': source.stem, 'error': f'{type(exc).__name__}: {exc}'}
            failures.append(failure)
            failure_error = failure['error']
            print(f'FAILED page {source.stem}: {failure_error}', file=sys.stderr, flush=True)
            write_progress(output_dir, rows, failures)

    old_raw = aggregate_ratio(old_boundary_records)
    new_raw = aggregate_ratio(new_boundary_records)
    new_old_coords_raw = aggregate_ratio(new_old_coordinate_records)
    old_adjusted = aggregate_ratio(old_boundary_records, 'artifact_ratio')
    new_adjusted = aggregate_ratio(new_boundary_records, 'artifact_ratio')
    new_old_coords_adjusted = aggregate_ratio(new_old_coordinate_records, 'artifact_ratio')
    raw_reduction = 0.0
    if old_raw['mean'] > 0:
        raw_reduction = (1.0 - new_raw['mean'] / old_raw['mean']) * 100.0
    old_excess = max(0.0, old_adjusted['mean'] - 1.0)
    new_excess = max(0.0, new_adjusted['mean'] - 1.0)
    excess_reduction = 0.0
    if old_excess > 0:
        excess_reduction = (1.0 - new_excess / old_excess) * 100.0

    def metric_mean(variant: str, metric: str) -> float:
        values = [row['metrics'][variant][metric] for row in rows]
        return round(float(np.mean(values)), 6) if values else 0.0

    total_output_bytes = sum(row['balanced_bytes'] for row in rows)
    summary = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'environment': {
            'device': str(engine.device),
            'device_name': engine.device_name,
            'fp16': engine.use_fp16,
            'model_path': str(engine.model_path),
            'model_sha256': engine.model_hash,
        },
        'inputs': {
            'original_dir': str(original_dir),
            'legacy_dir': str(legacy_dir),
            'selected_pages': [item.stem for item in originals],
        },
        'success_count': len(rows),
        'failure_count': len(failures),
        'failures': failures,
        'total_seconds': round(time.perf_counter() - total_started, 4),
        'total_output_bytes': total_output_bytes,
        'total_output_mb': round(total_output_bytes / 1024**2, 4),
        'mean_inference_seconds': round(
            float(np.mean([row['inference']['inference_seconds'] for row in rows])),
            6,
        ) if rows else 0.0,
        'peak_memory_mb': max((row['inference']['peak_memory_mb'] for row in rows), default=0.0),
        'seams': {
            'raw': {
                'legacy_step480': old_raw,
                'v2_actual_step384': new_raw,
                'v2_at_legacy_coordinates_step480': new_old_coords_raw,
                'mean_reduction_percent': round(raw_reduction, 4),
            },
            'artifact_adjusted': {
                'legacy_step480': old_adjusted,
                'v2_actual_step384': new_adjusted,
                'v2_at_legacy_coordinates_step480': new_old_coords_adjusted,
                'legacy_mean_excess': round(old_excess, 6),
                'v2_mean_excess': round(new_excess, 6),
                'mean_excess_reduction_percent': round(excess_reduction, 4),
            },
        },
        'quality_means': {
            variant: {
                metric: metric_mean(variant, metric)
                for metric in ('laplacian_variance', 'roundtrip_psnr_db', 'flat_region_delta')
            }
            for variant in ('baseline', 'legacy_4k', 'balanced_area', 'balanced_lanczos', 'text_area')
        },
        'pages': rows,
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

    quality = summary['quality_means']
    seams = summary['seams']
    success_count = summary['success_count']
    failure_count = summary['failure_count']
    mean_inference_seconds = summary['mean_inference_seconds']
    peak_memory_mb = summary['peak_memory_mb']
    total_output_mb = summary['total_output_mb']
    raw_seams = seams['raw']
    adjusted_seams = seams['artifact_adjusted']
    legacy_raw = raw_seams['legacy_step480']
    v2_raw = raw_seams['v2_actual_step384']
    legacy_adjusted = adjusted_seams['legacy_step480']
    v2_adjusted = adjusted_seams['v2_actual_step384']
    raw_reduction_percent = raw_seams['mean_reduction_percent']
    excess_reduction_percent = adjusted_seams['mean_excess_reduction_percent']
    legacy_raw_mean = legacy_raw['mean']
    legacy_raw_p95 = legacy_raw['p95']
    legacy_raw_max = legacy_raw['max']
    v2_raw_mean = v2_raw['mean']
    v2_raw_p95 = v2_raw['p95']
    v2_raw_max = v2_raw['max']
    legacy_adjusted_mean = legacy_adjusted['mean']
    legacy_adjusted_p95 = legacy_adjusted['p95']
    legacy_adjusted_max = legacy_adjusted['max']
    v2_adjusted_mean = v2_adjusted['mean']
    v2_adjusted_p95 = v2_adjusted['p95']
    v2_adjusted_max = v2_adjusted['max']
    old_excess_report = adjusted_seams['legacy_mean_excess']
    new_excess_report = adjusted_seams['v2_mean_excess']
    report_lines = [
        '# EDSR V2 PPT Mode Benchmark',
        '',
        f'- Pages: {success_count} success, {failure_count} failed',
        f'- Device: {engine.device_name}',
        f'- Mean inference: {mean_inference_seconds:.3f} s/page',
        f'- Peak GPU memory: {peak_memory_mb:.2f} MB',
        f'- Balanced output total: {total_output_mb:.2f} MB',
        '- Default PPT downscale: Lanczos with luminance anti-halo',
        '',
        '## Raw Seam Metrics',
        '',
        '| Version | Mean ratio | P95 ratio | Max ratio |',
        '|---|---:|---:|---:|',
        f'| Legacy step 480 | {legacy_raw_mean:.3f} | {legacy_raw_p95:.3f} | {legacy_raw_max:.3f} |',
        f'| V2 actual step 384 | {v2_raw_mean:.3f} | {v2_raw_p95:.3f} | {v2_raw_max:.3f} |',
        '',
        f'- Raw mean-ratio reduction: {raw_reduction_percent:.2f}%',
        '- Raw maxima can include real slide borders that happen to cross a tile coordinate.',
        '',
        '## Baseline-Adjusted Seam Artifacts',
        '',
        '| Version | Mean ratio | P95 ratio | Max ratio | Mean excess |',
        '|---|---:|---:|---:|---:|',
        f'| Legacy step 480 | {legacy_adjusted_mean:.3f} | {legacy_adjusted_p95:.3f} | {legacy_adjusted_max:.3f} | {old_excess_report:.3f} |',
        f'| V2 actual step 384 | {v2_adjusted_mean:.3f} | {v2_adjusted_p95:.3f} | {v2_adjusted_max:.3f} | {new_excess_report:.3f} |',
        '',
        f'- Baseline-adjusted mean-excess reduction: {excess_reduction_percent:.2f}%',
        '- Adjustment divides out strong edges already present in the conventional 4K resize.',
        '',
        '## Quality Means',
        '',
        '| Variant | Laplacian variance | Roundtrip PSNR | Flat-region delta |',
        '|---|---:|---:|---:|',
    ]
    for variant in ('baseline', 'legacy_4k', 'balanced_area', 'balanced_lanczos', 'text_area'):
        values = quality[variant]
        laplacian = values['laplacian_variance']
        psnr = values['roundtrip_psnr_db']
        flat_delta = values['flat_region_delta']
        report_lines.append(
            f'| {variant} | {laplacian:.3f} | {psnr:.3f} dB | {flat_delta:.3f} |'
        )
    report_lines.extend(['', '## Failures', ''])
    if failures:
        for item in failures:
            failure_page = item['page']
            failure_error = item['error']
            report_lines.append(f'- Page {failure_page}: {failure_error}')
    else:
        report_lines.append('- None')
    (output_dir / 'summary.md').write_text('\n'.join(report_lines) + '\n', encoding='utf-8')
    print(json.dumps({key: summary[key] for key in ('success_count', 'failure_count', 'total_output_mb', 'seams')}, indent=2))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
