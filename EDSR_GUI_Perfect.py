'''EDSR v3.0 desktop GUI for PPT and photo enhancement.'''

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from tkinterdnd2 import DND_FILES, TkinterDnD

from edsr_engine import (
    EDSREngine,
    list_images,
    load_config,
    parse_target_size,
    save_config,
    unique_output_path,
)


MODE_LABELS = {
    '图片型 PPT 高清': 'ppt',
    '照片增强': 'photo',
    '原始 EDSR 4x': 'raw',
}
MODEL_LABELS = {
    'EDSR Baseline': 'edsr',
    'SwinIR-M': 'swinir',
    'HAT': 'hat',
}
PRESETS = {
    '极致清晰': (1.00, False),
    'PPT文字优先': (0.55, True),
    'PPT均衡': (0.70, True),
    '照片优先': (0.90, False),
    '纯EDSR': (1.00, False),
}


class EDSRApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.base_dir = Path(__file__).resolve().parent
        self.config, self.config_path = load_config()
        self.engine: EDSREngine | None = None
        self.inputs: list[Path] = []
        self.processing = False
        self.ui_queue: queue.Queue = queue.Queue()

        self.root.title('EDSR AI 图像增强 v3.0 + SwinIR')
        self.root.geometry('720x790')
        self.root.minsize(720, 790)
        self.root.configure(bg='#f4f6f8')

        output_setting = Path(str(self.config['output_dir'])).expanduser()
        if not output_setting.is_absolute():
            output_setting = self.base_dir / output_setting
        self.output_dir_var = tk.StringVar(value=str(output_setting.resolve()))
        default_model_name = str(self.config.get('default_model', 'edsr'))
        default_model_label = next(
            (label for label, key in MODEL_LABELS.items() if key == default_model_name),
            'EDSR Baseline',
        )
        self.model_name_var = tk.StringVar(value=default_model_label)
        if default_model_name == 'swinir':
            self.model_path_var = tk.StringVar(value=str(self.config.get('swinir_model_path', '')))
        else:
            self.model_path_var = tk.StringVar(value=str(self.config['model_path']))
        default_mode = str(self.config.get('default_mode', 'raw'))
        default_mode_label = next(
            (label for label, key in MODE_LABELS.items() if key == default_mode),
            '原始 EDSR 4x',
        )
        self.mode_var = tk.StringVar(value=default_mode_label)
        self.preset_var = tk.StringVar(value='极致清晰')
        self.target_var = tk.StringVar(value='4K 3840x2160')
        self.custom_target_var = tk.StringVar(value='3840x2160')
        self.strength_var = tk.DoubleVar(value=float(self.config['default_strength']))
        self.strength_text_var = tk.StringVar(value=f'{self.strength_var.get() * 100:.0f}%')
        self.ratio_var = tk.StringVar(value='轻微拉伸至16:9')
        self.downscale_var = tk.StringVar(value='Lanczos（边缘更锐）')
        self.anti_halo_var = tk.BooleanVar(value=bool(self.config['anti_halo']))
        self.fp16_var = tk.BooleanVar(value=bool(self.config['use_fp16']))
        self.remove_bg_var = tk.BooleanVar(value=False)
        self.sharpen_amount_var = tk.DoubleVar(value=float(self.config.get('sharpen', 0.5)))
        self.sharpen_text_var = tk.StringVar(value=f'锐化{self.sharpen_amount_var.get():.1f}')
        self.status_var = tk.StringVar(value='正在加载模型...')
        self.detail_var = tk.StringVar(value='')
        self.selection_var = tk.StringVar(value='尚未选择图片')
        self.progress_var = tk.DoubleVar(value=0)

        self.setup_ui()
        self.root.after(50, self.poll_ui_queue)
        self.load_engine_async()

        if len(sys.argv) > 1 and Path(sys.argv[1]).exists():
            self.set_inputs([Path(sys.argv[1])])

    def setup_ui(self) -> None:
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background='#f4f6f8')
        style.configure('TLabelframe', background='#f4f6f8', bordercolor='#ccd4dc')
        style.configure('TLabelframe.Label', background='#f4f6f8', foreground='#24313d', font=('Microsoft YaHei UI', 10, 'bold'))
        style.configure('TLabel', background='#f4f6f8', foreground='#24313d', font=('Microsoft YaHei UI', 9))
        style.configure('Primary.TButton', font=('Microsoft YaHei UI', 10, 'bold'))

        header = tk.Frame(self.root, bg='#176b5b', height=82)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(
            header,
            text='EDSR AI 图像增强 v3.0 + SwinIR',
            font=('Microsoft YaHei UI', 22, 'bold'),
            bg='#176b5b',
            fg='white',
        ).pack(anchor='w', padx=26, pady=(14, 0))
        tk.Label(
            header,
            text='无接缝分块 · 图片型PPT 4K输出 · EDSR/SwinIR 双模型',
            font=('Microsoft YaHei UI', 10),
            bg='#176b5b',
            fg='#d8eee9',
        ).pack(anchor='w', padx=27, pady=(2, 0))

        main = ttk.Frame(self.root, padding=(20, 14))
        main.pack(fill=tk.BOTH, expand=True)
        self._build_input_panel(main)
        self._build_settings_panel(main)
        self._build_model_panel(main)
        self._build_action_panel(main)

    def _build_input_panel(self, parent: ttk.Frame) -> None:
        panel = ttk.LabelFrame(parent, text='输入与输出', padding=10)
        panel.pack(fill=tk.X, pady=(0, 10))
        self.drop_label = tk.Label(
            panel,
            textvariable=self.selection_var,
            height=3,
            bg='white',
            fg='#475569',
            relief=tk.SOLID,
            bd=1,
            font=('Microsoft YaHei UI', 10),
        )
        self.drop_label.pack(fill=tk.X, pady=(0, 8))
        self.drop_label.drop_target_register(DND_FILES)
        self.drop_label.dnd_bind('<<Drop>>', self.on_drop)

        buttons = ttk.Frame(panel)
        buttons.pack(fill=tk.X)
        ttk.Button(buttons, text='选择图片', command=self.select_files).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(buttons, text='选择文件夹', command=self.select_folder).pack(side=tk.LEFT, padx=6)
        ttk.Button(buttons, text='输出目录', command=self.choose_output_dir).pack(side=tk.LEFT, padx=6)
        ttk.Label(buttons, textvariable=self.output_dir_var).pack(side=tk.LEFT, padx=(12, 0), fill=tk.X, expand=True)

    def _build_settings_panel(self, parent: ttk.Frame) -> None:
        panel = ttk.LabelFrame(parent, text='处理参数', padding=10)
        panel.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(panel, text='处理模式').grid(row=0, column=0, sticky='w', pady=4)
        mode_box = ttk.Combobox(panel, textvariable=self.mode_var, values=list(MODE_LABELS), state='readonly', width=20)
        mode_box.grid(row=0, column=1, sticky='w', padx=(8, 20), pady=4)
        mode_box.bind('<<ComboboxSelected>>', self.on_mode_changed)

        ttk.Label(panel, text='推荐预设').grid(row=0, column=2, sticky='w', pady=4)
        preset_box = ttk.Combobox(panel, textvariable=self.preset_var, values=list(PRESETS), state='readonly', width=18)
        preset_box.grid(row=0, column=3, sticky='w', padx=(8, 0), pady=4)
        preset_box.bind('<<ComboboxSelected>>', self.apply_preset)

        ttk.Label(panel, text='输出尺寸').grid(row=1, column=0, sticky='w', pady=4)
        target_box = ttk.Combobox(
            panel,
            textvariable=self.target_var,
            values=['4K 3840x2160', '4096x2304', '自定义'],
            state='readonly',
            width=20,
        )
        target_box.grid(row=1, column=1, sticky='w', padx=(8, 20), pady=4)
        target_box.bind('<<ComboboxSelected>>', self.on_target_changed)

        ttk.Label(panel, text='自定义').grid(row=1, column=2, sticky='w', pady=4)
        self.custom_target_entry = ttk.Entry(panel, textvariable=self.custom_target_var, width=20, state='disabled')
        self.custom_target_entry.grid(row=1, column=3, sticky='w', padx=(8, 0), pady=4)

        ttk.Label(panel, text='EDSR强度').grid(row=2, column=0, sticky='w', pady=4)
        strength = ttk.Scale(panel, from_=0.40, to=1.00, variable=self.strength_var, command=self.update_strength_label)
        strength.grid(row=2, column=1, columnspan=2, sticky='ew', padx=(8, 10), pady=4)
        ttk.Label(panel, textvariable=self.strength_text_var, width=6).grid(row=2, column=3, sticky='w', pady=4)

        ttk.Label(panel, text='比例处理').grid(row=3, column=0, sticky='w', pady=4)
        ttk.Combobox(
            panel,
            textvariable=self.ratio_var,
            values=['轻微拉伸至16:9', '保持比例并居中补边'],
            state='readonly',
            width=20,
        ).grid(row=3, column=1, sticky='w', padx=(8, 20), pady=4)

        ttk.Label(panel, text='回缩算法').grid(row=3, column=2, sticky='w', pady=4)
        ttk.Combobox(
            panel,
            textvariable=self.downscale_var,
            values=['Area（文字更稳）', 'Lanczos（边缘更锐）'],
            state='readonly',
            width=18,
        ).grid(row=3, column=3, sticky='w', padx=(8, 0), pady=4)

        options = ttk.Frame(panel)
        options.grid(row=4, column=0, columnspan=4, sticky='w', pady=(7, 0))
        ttk.Checkbutton(options, text='轻量抗光晕', variable=self.anti_halo_var).pack(side=tk.LEFT, padx=(0, 18))
        ttk.Checkbutton(options, text='FP16加速', variable=self.fp16_var).pack(side=tk.LEFT, padx=(0, 18))
        ttk.Checkbutton(options, text='去除近白背景', variable=self.remove_bg_var).pack(side=tk.LEFT, padx=(0, 18))
        ttk.Label(options, text='锐化').pack(side=tk.LEFT, padx=(0, 4))
        ttk.Scale(options, from_=0.0, to=1.0, variable=self.sharpen_amount_var, command=self.update_sharpen_label, length=100).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(options, textvariable=self.sharpen_text_var, width=6).pack(side=tk.LEFT)
        panel.columnconfigure(2, weight=1)

    def _build_model_panel(self, parent: ttk.Frame) -> None:
        panel = ttk.LabelFrame(parent, text='模型', padding=10)
        panel.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(panel, text='模型架构').grid(row=0, column=0, sticky='w', pady=4)
        model_box = ttk.Combobox(panel, textvariable=self.model_name_var, values=list(MODEL_LABELS), state='readonly', width=16)
        model_box.grid(row=0, column=1, sticky='w', padx=(8, 20), pady=4)
        model_box.bind('<<ComboboxSelected>>', self.on_model_changed)

        ttk.Label(panel, text='权重文件').grid(row=1, column=0, sticky='w', pady=4)
        ttk.Label(panel, textvariable=self.model_path_var).grid(row=1, column=1, columnspan=2, sticky='w', padx=(8, 0))
        ttk.Button(panel, text='选择模型', command=self.choose_model).grid(row=1, column=3, sticky='e', padx=(8, 0))

    def on_model_changed(self, _event=None) -> None:
        model_name = MODEL_LABELS[self.model_name_var.get()]
        if model_name == 'swinir':
            swinir_path = self.config.get('swinir_model_path', '')
            self.model_path_var.set(swinir_path)
            self.status_var.set('已切换至 SwinIR-M（文字/Logo 更清晰，tile=256）')
        else:
            self.model_path_var.set(str(self.config['model_path']))
            self.status_var.set('已切换至 EDSR Baseline')
        self.engine = None

    def _build_action_panel(self, parent: ttk.Frame) -> None:
        panel = ttk.Frame(parent)
        panel.pack(fill=tk.BOTH, expand=True)
        self.start_button = ttk.Button(panel, text='开始增强', style='Primary.TButton', command=self.start_processing)
        self.start_button.pack(fill=tk.X, ipady=7)
        self.progress = ttk.Progressbar(panel, variable=self.progress_var, maximum=100, mode='determinate')
        self.progress.pack(fill=tk.X, pady=(12, 7))
        ttk.Label(panel, textvariable=self.status_var, font=('Microsoft YaHei UI', 10, 'bold')).pack(anchor='w')
        ttk.Label(panel, textvariable=self.detail_var, wraplength=660, justify=tk.LEFT).pack(anchor='w', pady=(5, 0))
        footer = ttk.Frame(panel)
        footer.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(footer, text='v3.0 + SwinIR').pack(side=tk.LEFT)
        ttk.Button(footer, text='打开输出目录', command=self.open_output_dir).pack(side=tk.RIGHT)

    def update_strength_label(self, _value=None) -> None:
        self.strength_text_var.set(f'{self.strength_var.get() * 100:.0f}%')

    def update_sharpen_label(self, _value=None) -> None:
        v = self.sharpen_amount_var.get()
        if v < 0.05:
            self.sharpen_text_var.set('锐化关')
        else:
            self.sharpen_text_var.set(f'锐化{v:.1f}')

    def apply_preset(self, _event=None) -> None:
        strength, anti_halo = PRESETS[self.preset_var.get()]
        self.strength_var.set(strength)
        self.anti_halo_var.set(anti_halo)
        self.update_strength_label()

    def on_target_changed(self, _event=None) -> None:
        state = 'normal' if self.target_var.get() == '自定义' else 'disabled'
        self.custom_target_entry.configure(state=state)

    def on_mode_changed(self, _event=None) -> None:
        is_ppt = MODE_LABELS[self.mode_var.get()] == 'ppt'
        if not is_ppt:
            self.status_var.set('照片/原始模式输出 EDSR 4x，不执行4K混合回缩')

    def ui(self, callback, *args) -> None:
        self.ui_queue.put((callback, args))

    def poll_ui_queue(self) -> None:
        try:
            while True:
                callback, args = self.ui_queue.get_nowait()
                callback(*args)
        except queue.Empty:
            pass
        self.root.after(50, self.poll_ui_queue)

    def load_engine_async(self) -> None:
        self.status_var.set('正在加载模型...')
        model_path = self.model_path_var.get()
        model_name = MODEL_LABELS[self.model_name_var.get()]
        use_fp16 = self.fp16_var.get()
        threading.Thread(
            target=self._load_engine_worker,
            args=(model_path, use_fp16, model_name),
            daemon=True,
        ).start()

    def _load_engine_worker(self, model_path: str, use_fp16: bool, model_name: str = 'edsr') -> None:
        try:
            engine = EDSREngine(
                model_path=model_path,
                device='auto',
                use_fp16=use_fp16,
                config_path=self.config_path,
                model_name=model_name,
            )
            self.engine = engine
            detail = f'{engine.device_name} | FP16={engine.use_fp16} | {engine.model_path}'
            self.ui(self.status_var.set, '模型就绪')
            self.ui(self.detail_var.set, detail)
        except Exception as exc:
            self.engine = None
            self.ui(self.status_var.set, '模型加载失败')
            self.ui(self.detail_var.set, f'{type(exc).__name__}: {exc}')

    def choose_model(self) -> None:
        selected = filedialog.askopenfilename(
            title='选择 EDSR 模型',
            filetypes=[('PyTorch模型', '*.pt *.pth'), ('所有文件', '*.*')],
        )
        if not selected:
            return
        self.model_path_var.set(selected)
        self.config['model_path'] = selected
        save_config(self.config, self.config_path)
        self.engine = None
        self.load_engine_async()

    def choose_output_dir(self) -> None:
        selected = filedialog.askdirectory(title='选择输出目录', initialdir=self.output_dir_var.get())
        if selected:
            self.output_dir_var.set(selected)

    def select_files(self) -> None:
        selected = filedialog.askopenfilenames(
            title='选择图片',
            filetypes=[('图片', '*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff'), ('所有文件', '*.*')],
        )
        if selected:
            self.set_inputs([Path(item) for item in selected])

    def select_folder(self) -> None:
        selected = filedialog.askdirectory(title='选择图片文件夹')
        if selected:
            self.set_inputs([Path(selected)])

    def on_drop(self, event) -> None:
        paths = [Path(item.strip('{}')) for item in self.root.tk.splitlist(event.data)]
        self.set_inputs(paths)

    def set_inputs(self, paths: list[Path]) -> None:
        self.inputs = [path.resolve() for path in paths if path.exists()]
        if not self.inputs:
            self.selection_var.set('未找到可用文件')
        elif len(self.inputs) == 1:
            self.selection_var.set(str(self.inputs[0]))
        else:
            self.selection_var.set(f'已选择 {len(self.inputs)} 个项目')

    def collect_images(self) -> list[Path]:
        images: list[Path] = []
        for item in self.inputs:
            images.extend(list_images(item))
        unique = []
        seen = set()
        for image in images:
            key = str(image.resolve()).casefold()
            if key not in seen:
                seen.add(key)
                unique.append(image.resolve())
        return unique

    def selected_target(self) -> tuple[int, int]:
        value = self.target_var.get()
        if value.startswith('4K'):
            return 3840, 2160
        if value.startswith('4096'):
            return 4096, 2304
        return parse_target_size(self.custom_target_var.get())

    def output_suffix(self, mode: str, target: tuple[int, int]) -> str:
        model_name = MODEL_LABELS[self.model_name_var.get()]
        if mode == 'ppt':
            label = '4K' if target == (3840, 2160) else f'{target[0]}x{target[1]}'
            return f'_PPT_{label}'
        if mode == 'photo':
            return '_PHOTO_4x'
        if model_name == 'swinir':
            return '_SwinIR_4x'
        return '_EDSR_4x'

    def start_processing(self) -> None:
        if self.processing:
            return
        try:
            images = self.collect_images()
            if not images:
                raise ValueError('请先选择图片或图片文件夹')
            target = self.selected_target()
            output_dir = Path(self.output_dir_var.get()).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            settings = {
                'mode': MODE_LABELS[self.mode_var.get()],
                'ratio': 'stretch' if self.ratio_var.get().startswith('轻微拉伸') else 'pad',
                'downscale': 'area' if self.downscale_var.get().startswith('Area') else 'lanczos',
                'strength': float(self.strength_var.get()),
                'anti_halo': bool(self.anti_halo_var.get()),
                'fp16': bool(self.fp16_var.get()),
                'remove_background': bool(self.remove_bg_var.get()),
                'sharpen': float(self.sharpen_amount_var.get()),
                'model_path': self.model_path_var.get(),
                'tile_core': int(self.config['tile_core']),
                'tile_context': int(self.config['tile_context']),
                'anti_halo_amount': float(self.config['anti_halo_amount']),
            }
        except Exception as exc:
            messagebox.showerror('无法开始', str(exc))
            return
        self.processing = True
        self.start_button.configure(state='disabled')
        self.progress_var.set(0)
        threading.Thread(
            target=self._process_worker,
            args=(images, output_dir, target, settings),
            daemon=True,
        ).start()

    def _ensure_engine(self, model_path: str, requested_fp16: bool) -> EDSREngine:
        requested_model = Path(model_path).expanduser()
        if not requested_model.is_absolute():
            requested_model = self.config_path.parent / requested_model
        model_name = MODEL_LABELS[self.model_name_var.get()]
        if (
            self.engine is None
            or self.engine.use_fp16 != requested_fp16
            or self.engine.model_path != requested_model.resolve()
            or self.engine.model_name != model_name
        ):
            self.engine = EDSREngine(
                model_path=requested_model,
                device='auto',
                use_fp16=requested_fp16,
                config_path=self.config_path,
                model_name=model_name,
            )
        return self.engine

    def _process_worker(
        self,
        images: list[Path],
        output_dir: Path,
        target: tuple[int, int],
        settings: dict,
    ) -> None:
        manifest = {
            'started_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'output_dir': str(output_dir),
            'items': [],
        }
        failures = 0
        try:
            engine = self._ensure_engine(settings['model_path'], settings['fp16'])
            mode = settings['mode']
            ratio = settings['ratio']
            downscale = settings['downscale']
            suffix = self.output_suffix(mode, target)
            total_files = len(images)
            for file_index, source in enumerate(images, start=1):
                destination = unique_output_path(output_dir / f'{source.stem}{suffix}.png')

                def progress(done: int, total: int, message: str) -> None:
                    if not total:
                        return
                    overall = ((file_index - 1) + done / total) / total_files * 100
                    self.ui(self.progress_var.set, overall)
                    self.ui(self.status_var.set, f'[{file_index}/{total_files}] {source.name} · {message}')

                started = time.perf_counter()
                try:
                    metadata = engine.process_file(
                        source,
                        destination,
                        mode=mode,
                        target_size=target,
                        tile_core=settings['tile_core'],
                        tile_context=settings['tile_context'],
                        strength=settings['strength'],
                        ratio_strategy=ratio,
                        downscale=downscale,
                        anti_halo=settings['anti_halo'],
                        anti_halo_amount=settings['anti_halo_amount'],
                        remove_background=settings['remove_background'],
                        sharpen=settings['sharpen'],
                        progress=progress,
                    )
                    metadata['status'] = 'success'
                    metadata['total_seconds'] = round(time.perf_counter() - started, 4)
                    manifest['items'].append(metadata)
                    size_mb = metadata['output_bytes'] / 1024**2
                    input_size = metadata['input_size']
                    edsr_size = metadata['edsr_size']
                    output_size = metadata['output_size']
                    total_seconds = metadata['total_seconds']
                    self.ui(
                        self.detail_var.set,
                        f'{input_size} → {edsr_size} → {output_size} | '
                        f'{total_seconds:.2f}s | {size_mb:.2f} MB | {engine.device_name}',
                    )
                except Exception as exc:
                    failures += 1
                    manifest['items'].append(
                        {
                            'input': str(source),
                            'output': str(destination),
                            'status': 'failed',
                            'error': f'{type(exc).__name__}: {exc}',
                        }
                    )

            manifest['finished_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
            manifest['success_count'] = len(images) - failures
            manifest['failure_count'] = failures
            timestamp = time.strftime('%Y%m%d_%H%M%S')
            manifest_path = output_dir / f'gui_manifest_{timestamp}.json'
            with manifest_path.open('w', encoding='utf-8') as handle:
                json.dump(manifest, handle, ensure_ascii=False, indent=2)
                handle.write('\n')
            self.ui(self.progress_var.set, 100)
            if failures:
                self.ui(self.status_var.set, f'完成，成功 {len(images) - failures}，失败 {failures}')
            else:
                self.ui(self.status_var.set, f'全部完成，共 {len(images)} 张')
            self.ui(messagebox.showinfo, '处理完成', f'输出目录：\n{output_dir}\n\n成功 {len(images) - failures}，失败 {failures}')
        except Exception as exc:
            self.ui(self.status_var.set, '处理失败')
            self.ui(self.detail_var.set, f'{type(exc).__name__}: {exc}')
            self.ui(messagebox.showerror, '处理失败', f'{type(exc).__name__}: {exc}')
        finally:
            self.processing = False
            self.ui(self.start_button.configure, {'state': 'normal'})

    def open_output_dir(self) -> None:
        output_dir = Path(self.output_dir_var.get()).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(output_dir)


def smoke_test() -> int:
    engine = EDSREngine(device='auto', use_fp16=False)
    print(
        json.dumps(
            {
                'status': 'ok',
                'device': str(engine.device),
                'device_name': engine.device_name,
                'model_path': str(engine.model_path),
                'model_sha256': engine.model_hash,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == '__main__':
    if '--smoke-test' in sys.argv:
        raise SystemExit(smoke_test())
    root = TkinterDnD.Tk()
    app = EDSRApp(root)
    root.mainloop()
