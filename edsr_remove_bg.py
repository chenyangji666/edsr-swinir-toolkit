'''Compatibility wrapper: EDSR x4 plus near-white background removal.'''

from __future__ import annotations

import sys

from edsr_cli import main


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python edsr_remove_bg.py INPUT [--output OUTPUT]')
        raise SystemExit(2)
    arguments = [sys.argv[1], '--mode', 'raw', '--remove-bg'] + sys.argv[2:]
    raise SystemExit(main(arguments))
