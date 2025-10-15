import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from pathlib import Path
import numpy as np
from core.ops_registry import get_titles, get_spec, call_operation


# ====== ЦВЕТА И СТИЛЬ ======
BG_MAIN = "#2B2B2B"      # общий фон
BG_PANEL = "#3A3C3E"     # панели
FG_TEXT = "#E0E0E0"      # текст
ACCENT = "#5A8DEE"       # кнопки и активные элементы
FG_DISABLED = "#888"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image App — Enhanced UI")
        self.geometry("1200x750")
        self.configure(bg=BG_MAIN)

        self.image_path = None
        self.image_pil = None
        self.image_proc_pil = None
        self.fit_to_window = True
        self._param_vars = {}

        self._create_styles()
        self._build_ui()

    # ===================== UI СТИЛИ =====================
    def _create_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure("TFrame", background=BG_MAIN)
        style.configure("TopBar.TFrame", background=BG_PANEL)
        style.configure("TLabel", background=BG_MAIN, foreground=FG_TEXT)
        style.configure("Preview.TLabel", background=BG_PANEL, foreground=FG_TEXT)

        # Скруглённые кнопки
        style.configure(
            "Rounded.TButton",
            padding=6,
            relief="flat",
            background=ACCENT,
            foreground="white",
            borderwidth=0,
            focusthickness=3,
            focuscolor=ACCENT
        )
        style.map("Rounded.TButton",
                  background=[("active", "#6B9BFF"), ("pressed", "#4A7EE0")])

        style.configure("TCheckbutton", background=BG_PANEL, foreground=FG_TEXT)

        style.configure("TCombobox", fieldbackground=BG_MAIN, background=BG_PANEL,
                        foreground=FG_TEXT, bordercolor="#444", relief="flat")

    # ===================== ПОСТРОЕНИЕ UI =====================
    def _build_ui(self):
        # === Верхняя панель ===
        top = ttk.Frame(self, style="TopBar.TFrame")
        top.pack(side=tk.TOP, fill=tk.X, pady=4)

        ttk.Button(top, text="📂 Open", style="Rounded.TButton",
                   command=self.open_image).pack(side=tk.LEFT, padx=6, pady=6)
        ttk.Button(top, text="💾 Save", style="Rounded.TButton",
                   command=self.save_image).pack(side=tk.LEFT, padx=6, pady=6)

        self._fit_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Fit to window", variable=self._fit_var,
                        command=self.toggle_fit).pack(side=tk.LEFT, padx=10)

        ttk.Label(top, text="Operation:", background=BG_PANEL,
                  foreground=FG_TEXT).pack(side=tk.LEFT, padx=(16, 6))

        titles = get_titles()
        self.op_var = tk.StringVar(value=titles[0] if titles else "")
        self.op_combo = ttk.Combobox(top, textvariable=self.op_var, width=28,
                                     values=titles, state="readonly")
        self.op_combo.pack(side=tk.LEFT, padx=4, pady=6)
        self.op_combo.bind("<<ComboboxSelected>>", lambda e: self._build_param_form())

        # Панель параметров
        self.param_panel = ttk.Frame(top, style="TopBar.TFrame")
        self.param_panel.pack(side=tk.LEFT, padx=10)

        self._build_param_form()

        ttk.Button(top, text="🚀 Apply", style="Rounded.TButton",
                   command=self.apply_operation).pack(side=tk.LEFT, padx=10, pady=6)

        # === Центральная область ===
        paned = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        paned.pack(expand=True, fill=tk.BOTH, padx=8, pady=8)

        left = ttk.Frame(paned, style="TFrame")
        right = ttk.Frame(paned, style="TFrame")
        paned.add(left, weight=1)
        paned.add(right, weight=1)

        ttk.Label(left, text="Original").pack(anchor="w", padx=6, pady=(4, 0))
        ttk.Label(right, text="Processed").pack(anchor="w", padx=6, pady=(4, 0))

        self.left_preview = ttk.Label(left, style="Preview.TLabel")
        self.right_preview = ttk.Label(right, style="Preview.TLabel")
        self.left_preview.pack(expand=True, fill=tk.BOTH, padx=6, pady=6)
        self.right_preview.pack(expand=True, fill=tk.BOTH, padx=6, pady=6)

        # === Статус бар ===
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self, textvariable=self.status_var, anchor="w", background=BG_PANEL,
                  foreground=FG_TEXT).pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=3)

    # ===================== ФОРМА ПАРАМЕТРОВ =====================
    def _build_param_form(self):
        for w in self.param_panel.winfo_children():
            w.destroy()
        self._param_vars.clear()

        op = self.op_var.get()
        spec = get_spec(op)
        if not spec:
            ttk.Label(self.param_panel, text="(no params)",
                      background=BG_PANEL, foreground=FG_DISABLED).pack(side=tk.LEFT, padx=6)
            return

        for field in spec:
            ftype = field.type
            name = field.name
            label = field.label
            ttk.Label(self.param_panel, text=label + ":", background=BG_PANEL,
                      foreground=FG_TEXT).pack(side=tk.LEFT, padx=(6, 4))
            if ftype == "bool":
                var = tk.BooleanVar(value=bool(field.default))
                ttk.Checkbutton(self.param_panel, variable=var).pack(side=tk.LEFT, padx=(0, 8))
            elif ftype == "int":
                var = tk.IntVar(value=int(field.default))
                ttk.Spinbox(self.param_panel, from_=field.min or 0, to=field.max or 999,
                            increment=field.step or 1, width=6,
                            textvariable=var, justify="center").pack(side=tk.LEFT, padx=(0, 8))
            elif ftype == "float":
                var = tk.DoubleVar(value=float(field.default))
                ttk.Entry(self.param_panel, width=7, textvariable=var, justify="center").pack(side=tk.LEFT, padx=(0, 8))
            else:
                var = tk.StringVar(value=str(field.default))
                ttk.Entry(self.param_panel, width=12, textvariable=var, justify="center").pack(side=tk.LEFT, padx=(0, 8))
            self._param_vars[name] = var

    def _read_params(self):
        out = {}
        for name, var in self._param_vars.items():
            try:
                out[name] = var.get()
            except Exception:
                out[name] = None
        return out

    # ===================== КОМАНДЫ =====================
    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff")])
        if not path:
            return
        self.image_path = Path(path)
        from PIL import Image
        self.image_pil = Image.open(self.image_path).convert("RGB")
        self.image_proc_pil = None
        self.status_var.set(f"Loaded: {self.image_path.name}")
        self._refresh_previews()

    def save_image(self):
        target = self.image_proc_pil or self.image_pil
        if target is None:
            messagebox.showinfo("Info", "No image loaded.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png")
        if not path:
            return
        target.save(path)
        self.status_var.set(f"Saved: {Path(path).name}")

    def toggle_fit(self):
        self.fit_to_window = not self.fit_to_window
        self._refresh_previews()

    def _make_preview(self, widget, img):
        w = widget.winfo_width() or 800
        h = widget.winfo_height() or 600
        if self.fit_to_window:
            scale = min(w / img.width, h / img.height)
            img = img.resize((int(img.width * scale), int(img.height * scale)))
        return ImageTk.PhotoImage(img)

    def _refresh_previews(self):
        if self.image_pil is None:
            return
        from PIL import ImageTk
        self.photo_left = self._make_preview(self.left_preview, self.image_pil)
        self.left_preview.configure(image=self.photo_left)
        right = self.image_proc_pil or self.image_pil
        self.photo_right = self._make_preview(self.right_preview, right)
        self.right_preview.configure(image=self.photo_right)

    def apply_operation(self):
        if self.image_pil is None:
            messagebox.showinfo("Info", "Open an image first.")
            return
        op = self.op_var.get()
        params = self._read_params()
        try:
            self.image_proc_pil = call_operation(op, self.image_pil, params)
            self._refresh_previews()
            self.status_var.set(f"Applied: {op}")
        except Exception as ex:
            messagebox.showerror("Error", f"{op}: {ex}")
