'''Command-line interface for the shared EDSR engine.'''

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from edsr_engine import (
    EDSREngine,
    list_images,
    load_config,
    parse_target_size,
    unique_output_path,
)


PRESETS = {
    'text': {'strength': 0.55, 'anti_halo': True},
    'balanced': {'strength': 0.70, 'anti_halo': True},
    'photo': {'strength': 0.90, 'anti_halo': False},
    'pure': {'strength': 1.00, 'anti_halo': False},
}


def target_value(value: str) -> tuple[int, int]:
    normalized = value.lower().strip()
    aliases = {
        '4k': (3840, 2160),
        'uhd': (3840, 2160),
        '4096': (4096, 2304),
        'dci': (4096, 2304),
    }
    try:
        if normalized in aliases:
            return aliases[normalized]
        return parse_target_size(normalized)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='EDSR v3.0 image and PPT enhancement')
    parser.add_argument('input', help='Input image or folder')
    parser.add_argument('-o', '--output', help='Output file for one image or output folder for batch')
    parser.add_argument('--mode', choices=['ppt', 'photo', 'raw'], default=None)
    parser.add_argument('--preset', choices=sorted(PRESETS), default='pure')
    parser.add_argument('--target', type=target_value, default=None, help='4k, 4096, or WIDTHxHEIGHT')
    parser.add_argument('--strength', type=float, default=None, help='EDSR blend strength from 0 to 1')
    parser.add_argument('--ratio', choices=['stretch', 'pad'], default=None)
    parser.add_argument('--downscale', choices=['area', 'lanczos'], default=None)
    parser.add_argument('--anti-halo', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--anti-halo-amount', type=float, default=None)
    parser.add_argument('--tile-core', type=int, default=None)
    parser.add_argument('--tile-context', type=int, default=None)
    parser.add_argument('--device', default='auto', help='auto, cuda, cuda:0, or cpu')
    parser.add_argument('--fp16', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--model', help='Override model path')
    parser.add_argument('--model-name', choices=['edsr', 'swinir', 'hat'], default=None,
                        help='Model architecture: edsr, swinir, or hat')
    parser.add_argument('--swinir-tile', type=int, default=None, help='SwinIR tile size (default: 256)')
    parser.add_argument('--swinir-tile-overlap', type=int, default=None, help='SwinIR tile overlap (default: 32)')
    parser.add_argument('--hat-tile', type=int, default=None, help='HAT tile size (default: 256)')
    parser.add_argument('--hat-tile-overlap', type=int, default=None, help='HAT tile overlap (default: 32)')
    parser.add_argument('--sharpen', type=float, default=None, help='Post-sharpen amount: 0=off, 0.3=light, 0.5=medium')
    parser.add_argument('--config', help='Override config.json path')
    parser.add_argument('--remove-bg', action='store_true', help='Remove near-white background')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing outputs, never inputs')
    parser.add_argument('--quiet', action='store_true')
    return parser


def resolve_settings(args: argparse.Namespace) -> dict:
    config, config_path = load_config(args.config)
    preset = PRESETS[args.preset]
    mode = args.mode or str(config['default_mode'])
    target = args.target or parse_target_size(str(config['default_target']))
    strength = args.strength if args.strength is not None else preset['strength']
    anti_halo = args.anti_halo if args.anti_halo is not None else preset['anti_halo']
    fp16 = args.fp16 if args.fp16 is not None else bool(config['use_fp16'])
    settings = {
        'config': config,
        'config_path': config_path,
        'mode': mode,
        'target_size': target,
        'strength': float(strength),
        'ratio_strategy': args.ratio or str(config['ratio_strategy']),
        'downscale': args.downscale or str(config['downscale']),
        'anti_halo': bool(anti_halo),
        'anti_halo_amount': (
            float(args.anti_halo_amount)
            if args.anti_halo_amount is not None
            else float(config['anti_halo_amount'])
        ),
        'tile_core': args.tile_core or int(config['tile_core']),
        'tile_context': args.tile_context if args.tile_context is not None else int(config['tile_context']),
        'fp16': fp16,
        'sharpen': args.sharpen if args.sharpen is not None else float(config.get('sharpen', 0.0)),
    }
    if not 0 <= settings['strength'] <= 1:
        raise ValueError('--strength must be between 0 and 1')
    if not 0 <= settings['anti_halo_amount'] <= 1:
        raise ValueError('--anti-halo-amount must be between 0 and 1')
    return settings


def output_suffix(mode: str, target: tuple[int, int], model_name: str = 'edsr') -> str:
    if mode == 'ppt':
        label = '4K' if target == (3840, 2160) else f'{target[0]}x{target[1]}'
        return f'_PPT_{label}'
    if mode == 'photo':
        return '_PHOTO_4x'
    if model_name == 'swinir':
        return '_SwinIR_4x'
    if model_name == 'hat':
        return '_HAT_4x'
    return '_EDSR_4x'


def resolve_output_paths(
    inputs: list[Path],
    output_arg: str | None,
    config: dict,
    mode: str,
    target: tuple[int, int],
    overwrite: bool,
    model_name: str = 'edsr',
) -> tuple[Path, list[Path]]:
    suffix = output_suffix(mode, target, model_name)
    if len(inputs) == 1 and output_arg and Path(output_arg).suffix.lower() == '.png':
        output_dir = Path(output_arg).expanduser().resolve().parent
        candidates = [Path(output_arg).expanduser().resolve()]
    else:
        if output_arg:
            output_dir = Path(output_arg).expanduser().resolve()
        else:
            configured = Path(str(config['output_dir'])).expanduser()
            if not configured.is_absolute():
                configured = Path(__file__).resolve().parent / configured
            output_dir = configured.resolve()
        candidates = [output_dir / f'{source.stem}{suffix}.png' for source in inputs]
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for source, candidate in zip(inputs, candidates):
        resolved = candidate.resolve()
        if resolved == source.resolve():
            raise ValueError(f'Output would overwrite input: {source}')
        outputs.append(resolved if overwrite else unique_output_path(resolved))
    return output_dir, outputs


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = resolve_settings(args)
        model_name = args.model_name or str(settings['config'].get('default_model', 'edsr'))
        inputs = list_images(args.input)
        if not inputs:
            raise ValueError('No supported images found')
        output_dir, outputs = resolve_output_paths(
            inputs,
            args.output,
            settings['config'],
            settings['mode'],
            settings['target_size'],
            args.overwrite,
            model_name,
        )
        engine = EDSREngine(
            model_path=args.model,
            device=args.device,
            use_fp16=settings['fp16'],
            config_path=settings['config_path'],
            model_name=model_name,
        )
        if args.swinir_tile is not None:
            engine.swinir_tile = args.swinir_tile
        if args.swinir_tile_overlap is not None:
            engine.swinir_tile_overlap = args.swinir_tile_overlap
        if hasattr(engine, 'hat_tile'):
            if args.hat_tile is not None:
                engine.hat_tile = args.hat_tile
            if args.hat_tile_overlap is not None:
                engine.hat_tile_overlap = args.hat_tile_overlap
    except Exception as exc:
        parser.error(str(exc))

    manifest = {
        'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'input': str(Path(args.input).expanduser().resolve()),
        'output_dir': str(output_dir),
        'mode': settings['mode'],
        'target_size': list(settings['target_size']),
        'strength': settings['strength'],
        'ratio_strategy': settings['ratio_strategy'],
        'downscale': settings['downscale'],
        'anti_halo': settings['anti_halo'],
        'anti_halo_amount': settings['anti_halo_amount'],
        'tile_core': settings['tile_core'],
        'tile_context': settings['tile_context'],
        'device': str(engine.device),
        'device_name': engine.device_name,
        'fp16': engine.use_fp16,
        'model_name': model_name,
        'model_path': str(engine.model_path),
        'model_sha256': engine.model_hash,
        'items': [],
    }

    failures = 0
    for file_index, (source, destination) in enumerate(zip(inputs, outputs), start=1):
        current_tile = {'done': -1}

        def progress(done: int, total: int, message: str) -> None:
            if args.quiet or not total:
                return
            if done in {1, total} or done % 5 == 0:
                if done != current_tile['done']:
                    print(f'[{file_index}/{len(inputs)}] {source.name}: {message}', flush=True)
                    current_tile['done'] = done

        started = time.perf_counter()
        try:
            metadata = engine.process_file(
                source,
                destination,
                mode=settings['mode'],
                target_size=settings['target_size'],
                tile_core=settings['tile_core'],
                tile_context=settings['tile_context'],
                strength=settings['strength'],
                ratio_strategy=settings['ratio_strategy'],
                downscale=settings['downscale'],
                anti_halo=settings['anti_halo'],
                anti_halo_amount=settings['anti_halo_amount'],
                remove_background=args.remove_bg,
                sharpen=settings['sharpen'],
                progress=progress,
            )
            metadata['status'] = 'success'
            metadata['total_seconds'] = round(time.perf_counter() - started, 4)
            manifest['items'].append(metadata)
            if not args.quiet:
                size_mb = metadata['output_bytes'] / 1024**2
                total_seconds = metadata['total_seconds']
                print(f'OK {destination.name}: {size_mb:.2f} MB, {total_seconds:.2f}s')
        except Exception as exc:
            failures += 1
            manifest['items'].append(
                {
                    'input': str(source),
                    'output': str(destination),
                    'status': 'failed',
                    'error': f'{type(exc).__name__}: {exc}',
                    'total_seconds': round(time.perf_counter() - started, 4),
                }
            )
            print(f'FAILED {source.name}: {type(exc).__name__}: {exc}', file=sys.stderr)

    manifest['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    manifest['success_count'] = len(inputs) - failures
    manifest['failure_count'] = failures
    manifest_path = output_dir / 'manifest.json'
    with manifest_path.open('w', encoding='utf-8') as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    if not args.quiet:
        print(f'Manifest: {manifest_path}')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
