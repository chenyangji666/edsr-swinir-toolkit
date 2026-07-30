'''Initialize the real Tk GUI without showing a window.'''

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tkinterdnd2 import TkinterDnD
from EDSR_GUI_Perfect import EDSRApp


def main() -> int:
    root = TkinterDnD.Tk()
    root.withdraw()
    app = EDSRApp(root)
    deadline = time.time() + 20
    while app.engine is None and time.time() < deadline:
        root.update()
        time.sleep(0.05)
    for _ in range(3):
        root.update()
        time.sleep(0.05)
    result = {
        'engine_loaded': app.engine is not None,
        'status': app.status_var.get(),
        'detail': app.detail_var.get(),
        'window': root.geometry(),
        'mode': app.mode_var.get(),
        'output_dir': app.output_dir_var.get(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    root.destroy()
    return 0 if result['engine_loaded'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
