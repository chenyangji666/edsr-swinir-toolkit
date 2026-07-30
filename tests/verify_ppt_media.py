'''Verify embedded PPT media and selected PowerPoint exports.'''

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edsr_engine import read_image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--pptx', required=True)
    parser.add_argument('--source-dir', required=True)
    parser.add_argument('--export-dir')
    parser.add_argument('--json-out')
    args = parser.parse_args()
    pptx = Path(args.pptx).resolve()
    source_dir = Path(args.source_dir).resolve()
    source_hashes = {
        hashlib.sha256(path.read_bytes()).hexdigest(): path.name
        for path in source_dir.glob('*.png')
    }
    media = []
    with ZipFile(pptx) as archive:
        for name in sorted(item for item in archive.namelist() if item.startswith('ppt/media/')):
            data = archive.read(name)
            digest = hashlib.sha256(data).hexdigest()
            with Image.open(BytesIO(data)) as image:
                size = image.size
                image_format = image.format
            media.append(
                {
                    'name': name,
                    'size': list(size),
                    'format': image_format,
                    'bytes': len(data),
                    'hash_match': source_hashes.get(digest),
                }
            )
    comparisons = []
    if args.export_dir:
        export_dir = Path(args.export_dir).resolve()
        for page in (1, 8, 17, 30):
            source = read_image(source_dir / f'{page}.png')[:, :, :3]
            exported = read_image(export_dir / f'slide-{page:02d}.png')[:, :, :3]
            comparisons.append(
                {
                    'page': page,
                    'source_size': [source.shape[1], source.shape[0]],
                    'export_size': [exported.shape[1], exported.shape[0]],
                    'psnr_db': round(float(cv2.PSNR(source, exported)), 6),
                    'mean_abs_delta': round(float(cv2.absdiff(source, exported).mean()), 6),
                }
            )
    result = {
        'media_count': len(media),
        'media_sizes': sorted({tuple(item['size']) for item in media}),
        'media_formats': sorted({item['format'] for item in media}),
        'exact_hash_matches': sum(item['hash_match'] is not None for item in media),
        'unmatched_media': [item['name'] for item in media if item['hash_match'] is None],
        'powerpoint_exports': comparisons,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + '\n', encoding='utf-8')
    return 0 if result['exact_hash_matches'] == len(media) else 1


if __name__ == '__main__':
    raise SystemExit(main())
