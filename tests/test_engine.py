'''Focused regression tests for EDSR V2.'''

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from edsr_engine import EDSREngine, parse_target_size, read_image, write_image


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = EDSREngine(device='auto', use_fp16=False)

    def test_parse_target_size(self):
        self.assertEqual(parse_target_size('3840x2160'), (3840, 2160))
        self.assertEqual(parse_target_size('4096×2304'), (4096, 2304))
        with self.assertRaises(ValueError):
            parse_target_size('4k')

    def test_context_tiles_match_full_inference(self):
        rng = np.random.default_rng(20260728)
        image = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
        full = self.engine._infer_tile(image)
        tiled, metadata = self.engine.upscale_4x(image, tile_core=80, tile_context=48)
        self.assertEqual(tiled.shape, full.shape)
        self.assertEqual(metadata['tile_count'], 4)
        difference = np.abs(full.astype(np.int16) - tiled.astype(np.int16))
        self.assertLess(float(np.mean(difference)), 0.05)
        seam_x = 80 * 4
        seam_band = difference[:, seam_x - 2 : seam_x + 2]
        self.assertLess(float(np.mean(seam_band)), 0.10)

    def test_alpha_preserved_in_ppt_mode(self):
        image = np.zeros((36, 64, 4), dtype=np.uint8)
        image[:, :, :3] = (40, 120, 220)
        image[:, :, 3] = np.linspace(0, 255, 64, dtype=np.uint8)[None, :]
        result = self.engine.process_array(
            image,
            mode='ppt',
            target_size=(320, 180),
            tile_core=64,
            tile_context=16,
            strength=0.70,
        )
        self.assertEqual(result.image.shape, (180, 320, 4))
        self.assertTrue(result.metadata['alpha_preserved'])
        self.assertGreater(int(result.image[:, :, 3].max()), 250)
        self.assertLess(int(result.image[:, :, 3].min()), 5)

    def test_unicode_file_roundtrip_and_no_input_overwrite(self):
        image = np.full((12, 16, 3), (20, 80, 180), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / '中文输入.png'
            output = Path(temp_dir) / '中文输出.png'
            write_image(source, image)
            loaded = read_image(source)
            self.assertTrue(np.array_equal(image, loaded))
            with self.assertRaises(ValueError):
                self.engine.process_file(source, source, mode='raw', tile_core=64, tile_context=8)
            write_image(output, cv2.resize(image, (32, 24), interpolation=cv2.INTER_NEAREST))
            self.assertTrue(output.exists())

    def test_cpu_fallback_runs(self):
        cpu_engine = EDSREngine(device='cpu', use_fp16=True)
        image = np.full((8, 8, 3), 127, dtype=np.uint8)
        output, metadata = cpu_engine.upscale_4x(image, tile_core=64, tile_context=8)
        self.assertEqual(output.shape, (32, 32, 3))
        self.assertEqual(str(cpu_engine.device), 'cpu')
        self.assertFalse(cpu_engine.use_fp16)
        self.assertEqual(metadata['peak_memory_mb'], 0.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
