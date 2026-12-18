#!/usr/bin/env python3
import argparse
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import font as tkfont

import numpy as np
import serial
from PIL import Image, ImageTk

import matplotlib

IMAGE_BYTES = 64 * 64 * 3
START_BYTE = 0xA5
READY_BYTE = 0x55
ERROR_BYTE = 0xEE
RESULT_HEADER = 0xAA
RESULT_LENGTH = 14
CAM_BYTES = 256
BOOT_ERRORS = {1: "khởi tạo thẻ SD lỗi", 2: "đọc sector lỗi", 3: "sai magic"}
DEFAULT_PORT = "COM4"
DEFAULT_BAUD = 1_000_000
DEFAULT_CAM_LOW = 0.25
DEFAULT_CAM_HIGH = 0.60
HEAT_ALPHA = 0.45

CLASS_NAMES_VI = {
    1: ["Sẹo hoàng điểm", "Bình thường", "Bong võng mạc", "Viêm võng mạc sắc tố", "Không xác định"],
    2: ["Đục thủy tinh thể", "Phù gai thị", "Tăng nhãn áp", "Cận thị", "Không xác định"],
}
UNKNOWN_INDEX = 4
NORMAL_INDEX_CNN1 = 1

BG = "#E9EEF0"
HEADER_BG = "#14262E"
HEADER_TEXT = "#C5D3D9"
PANEL_DARK = "#0B0F12"
TAG_DARK = "#323538"
EMPTY_FILL = "#F8FAFB"
EMPTY_BORDER = "#B7C4CA"
EMPTY_TAG = "#DDE5E8"
EMPTY_TAG_TEXT = "#5A6B73"
EMPTY_TEXT = "#7D8D95"
EMPTY_ICON = "#AAB9C0"
CARD = "#FFFFFF"
INK = "#1C2B33"
MUTED = "#5A6B73"
TRACK = "#E2E8EB"
BAR = "#9FB0B8"
ACCENT = "#0F6B73"
ACCENT_HOVER = "#0B555D"
ACCENT_OFF = "#9DBFC3"
OK = "#2F7D4F"
BAD = "#C0392B"
WARN = "#B26A00"
IDLE = "#B7C4CA"
DOT = {"off": "#8FA3AA", "wait": "#E0A12B", "on": "#2ECC71", "error": "#E5645B"}

SEVERITY_COLOR = {"ok": OK, "bad": BAD, "warn": WARN, "idle": IDLE}


def short_name(name):
    return name.split(" (")[0]


def disease_name(source, class_index):
    if source == 0:
        return "Không xác định"
    names = CLASS_NAMES_VI.get(source, [])
    return names[class_index] if 0 <= class_index < len(names) else "Lớp %d" % class_index


def severity_of(source, class_index):
    if source == 0 or class_index == UNKNOWN_INDEX:
        return "warn"
    if source == 1 and class_index == NORMAL_INDEX_CNN1:
        return "ok"
    return "bad"


def load_image_64(path, module_dir):
    if module_dir and module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    import CNN_Search_BN as search

    result = search.load_resize_enhance(path, search.IMG_SIZE, search.ENHANCE_MODE)
    if isinstance(result, tuple):
        result = result[0]
    array = np.asarray(result)
    if array.dtype != np.uint8:
        array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
    if array.shape != (64, 64, 3):
        raise RuntimeError("load_resize_enhance trả về shape %s, cần (64, 64, 3)" % (array.shape,))
    return array


def read_exact(port, count, timeout_seconds):
    deadline = time.time() + timeout_seconds
    data = bytearray()
    while len(data) < count and time.time() < deadline:
        data.extend(port.read(count - len(data)))
    return bytes(data)


def wait_ready(port, timeout_seconds):
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        first = port.read(1)
        if not first:
            continue
        if first[0] == READY_BYTE:
            return True
        if first[0] == ERROR_BYTE:
            code = read_exact(port, 1, 1.0)
            number = code[0] if code else -1
            raise RuntimeError("FPGA báo lỗi khởi động: mã %d (%s)" % (number, BOOT_ERRORS.get(number, "không rõ")))
    return False


def run_image(port, image_bytes, result_timeout):
    port.reset_input_buffer()
    port.write(bytes([START_BYTE]) + image_bytes)
    port.flush()
    result = read_exact(port, RESULT_LENGTH, result_timeout)
    if len(result) != RESULT_LENGTH:
        raise RuntimeError("Chỉ nhận %d/%d byte kết quả (FPGA không trả lời)" % (len(result), RESULT_LENGTH))
    if result[0] != RESULT_HEADER:
        raise RuntimeError("Byte đầu = 0x%02X, mong 0xAA. Dữ liệu thô: %s" % (result[0], result.hex(" ")))
    cam_flag = result[13]
    if cam_flag not in (0, 1):
        raise RuntimeError("CAM_FLAG = 0x%02X, chỉ nhận 0 hoặc 1" % cam_flag)
    cam_u8 = []
    if cam_flag == 1:
        cam = read_exact(port, CAM_BYTES, result_timeout)
        if len(cam) != CAM_BYTES:
            raise RuntimeError("Chỉ nhận %d/%d byte CAM" % (len(cam), CAM_BYTES))
        cam_u8 = list(cam)
    return {
        "final_source": result[1],
        "final_class": result[2],
        "logits_cnn1": list(result[3:8]),
        "logits_cnn2": list(result[8:13]),
        "cam_flag": cam_flag,
        "cam_u8": cam_u8,
    }


def full_res_fov(crop, thr=12):
    from scipy import ndimage
    mask = ndimage.binary_fill_holes(crop.max(axis=2) > thr)
    lab, count = ndimage.label(mask)
    if count > 1:
        mask = lab == (1 + int(np.argmax(ndimage.sum(mask, lab, range(1, count + 1)))))
    return mask if mask.any() else np.ones(mask.shape, bool)


def build_heatmap_view(source_path, cam_u8, module_dir, cam_low, cam_high):
    if module_dir and module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    import torch
    import torch.nn.functional as F
    from scipy import ndimage
    from cam_best_cnn_v3 import load_raw, fov_mask, hw_heat

    raw = load_raw(source_path)
    height0, width0 = raw.shape[:2]
    crop = raw[:(height0 // 64) * 64, :(width0 // 64) * 64]
    height, width = crop.shape[:2]

    mask_in = fov_mask(raw)
    heat64 = hw_heat(torch.from_numpy(np.asarray(cam_u8, dtype=np.uint8).reshape(16, 16)),
                     torch.from_numpy(mask_in)).numpy()
    idx = ndimage.distance_transform_edt(~mask_in, return_distances=False, return_indices=True)
    heat64 = heat64[idx[0], idx[1]]
    heat = F.interpolate(torch.from_numpy(heat64)[None, None].float(), size=(height, width),
                         mode="bilinear", align_corners=False)[0, 0].numpy()

    fov = full_res_fov(crop)
    lab, count = ndimage.label(heat >= cam_low)
    strong = np.zeros(count + 1, bool)
    if count:
        peaks = np.asarray(ndimage.maximum(heat, lab, range(1, count + 1)))
        strong[1:] = peaks >= cam_high
    strong_px = strong[lab]
    low_vals = heat[fov & ~strong_px & (heat < cam_low)]
    bg_level = float(np.percentile(low_vals, 30)) if low_vals.size else 0.08
    if strong_px.any():
        dist = ndimage.distance_transform_edt(~strong_px)
        reach = 0.04 * min(height, width)
        keep = np.clip(1.0 - dist / reach, 0.0, 1.0)
        keep = keep * keep * (3.0 - 2.0 * keep)
        keep = ndimage.gaussian_filter(keep, 0.01 * min(height, width))
    else:
        keep = np.zeros_like(heat)
    heat = bg_level + (heat - bg_level) * keep
    rgba = matplotlib.colormaps["jet"](np.clip(heat, 0.0, 1.0))
    rgba[..., 3] = HEAT_ALPHA * fov
    return crop, rgba


def to_display_images(crop, rgba, limit=1600):
    base = np.asarray(crop)
    if base.dtype != np.uint8:
        base = np.clip(base * (255.0 if base.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    alpha = rgba[..., 3:4].astype(np.float32)
    mixed = base.astype(np.float32) * (1.0 - alpha) + rgba[..., :3].astype(np.float32) * 255.0 * alpha
    left = Image.fromarray(base)
    right = Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))
    left.thumbnail((limit, limit))
    right.thumbnail((limit, limit))
    return left, right


def load_preview(path, limit=1600):
    with Image.open(path) as source:
        preview = source.convert("RGB")
    preview.thumbnail((limit, limit))
    return preview


def round_rect(canvas, x0, y0, x1, y1, r, **kw):
    r = max(0.0, min(r, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    steps = 10
    pts = []
    for cx, cy, start in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for k in range(steps + 1):
            angle = math.radians(start + 90.0 * k / steps)
            pts.extend((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return canvas.create_polygon(pts, **kw)


class FlatButton(tk.Canvas):

    def __init__(self, gui, parent, text, command):
        px = gui.px
        self.gui = gui
        self.text = text
        self.command = command
        self.enabled = True
        self.hover = False
        width = gui.f_button.measure("Chọn ảnh") + px(36)
        super().__init__(parent, width=width, height=px(34), bg=HEADER_BG, highlightthickness=0, bd=0)
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        self.bind("<Button-1>", self._click)
        self.bind("<Configure>", lambda _e: self._draw())

    def _set_hover(self, flag):
        self.hover = flag
        self._draw()

    def _click(self, _event):
        if self.enabled:
            self.command()

    def configure_button(self, text=None, enabled=None):
        if text is not None:
            self.text = text
        if enabled is not None:
            self.enabled = enabled
        self.configure(cursor="hand2" if self.enabled else "arrow")
        self._draw()

    def _draw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        color = ACCENT_OFF if not self.enabled else (ACCENT_HOVER if self.hover else ACCENT)
        round_rect(self, 0, 0, w - 1, h - 1, self.gui.px(6), fill=color, outline=color)
        self.create_text(w / 2.0, h / 2.0, text=self.text, fill="white", font=self.gui.f_button)


class ImagePanel(tk.Canvas):

    def __init__(self, gui, parent, label, with_colorbar=False):
        super().__init__(parent, bg=BG, highlightthickness=0, bd=0, width=1, height=1)
        self.gui = gui
        self.label = label
        self.with_colorbar = with_colorbar
        self.mode = "empty"
        self.image = None
        self.message = ""
        self.photo = None
        self.bar_photo = None
        self._cache_key = None
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_empty(self, message="Chọn ảnh để bắt đầu", icon=True):
        self.mode, self.image, self.message, self.icon = "empty", None, message, icon
        self.redraw()

    def set_message(self, message):
        self.mode, self.image, self.message, self.icon = "empty", None, message, False
        self.redraw()

    def set_image(self, image):
        self.mode, self.image = "image", image
        self._cache_key = None
        self.redraw()

    def _tag(self, x, y, fill, text_color):
        gui = self.gui
        px = gui.px
        width = gui.f_tag.measure(self.label) + px(20)
        height = px(22)
        round_rect(self, x, y, x + width, y + height, height / 2.0, fill=fill, outline=fill)
        self.create_text(x + width / 2.0 + 1, y + height / 2.0 + 1, text=self.label, fill=text_color, font=gui.f_tag)

    def redraw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4 or h < 4:
            return
        gui = self.gui
        px = gui.px
        radius = px(10)
        if self.mode == "image" and self.image is not None:
            round_rect(self, 0, 0, w - 1, h - 1, radius, fill=PANEL_DARK, outline=PANEL_DARK)
            iw, ih = self.image.size
            scale = min(w / float(iw), h / float(ih))
            size = (max(1, int(round(iw * scale))), max(1, int(round(ih * scale))))
            if self._cache_key != size:
                self.photo = ImageTk.PhotoImage(self.image.resize(size, Image.LANCZOS))
                self._cache_key = size
            self.create_image((w - size[0] + 1) // 2, (h - size[1]) // 2, image=self.photo, anchor="nw")
            self._tag(px(12), px(10), TAG_DARK, "white")
            if self.with_colorbar:
                self._colorbar(w, h)
        else:
            round_rect(self, 1, 1, w - 2, h - 2, radius, fill=EMPTY_FILL, outline=EMPTY_BORDER,
                       width=2, dash=(6, 4))
            self._tag(px(12), px(10), EMPTY_TAG, EMPTY_TAG_TEXT)
            if self.message:
                cy = h / 2.0
                if getattr(self, "icon", False):
                    cx, ccy, rad = w / 2.0, cy - px(15), px(27)
                    self.create_oval(cx - rad, ccy - rad, cx + rad, ccy + rad, outline=EMPTY_ICON, width=2)
                    self.create_text(cx, ccy - px(1), text="+", fill=EMPTY_ICON, font=gui.f_plus)
                    self.create_text(cx, cy + px(32), text=self.message, fill=EMPTY_TEXT, font=gui.f_message)
                else:
                    self.create_text(w / 2.0, cy, text=self.message, fill=EMPTY_TEXT, font=gui.f_message)

    def _colorbar(self, w, h):
        px = self.gui.px
        top, bottom = px(50), h - px(50)
        left, right = w - px(10) - px(12), w - px(10)
        if bottom - top < 10:
            return
        rows = bottom - top
        ramp = matplotlib.colormaps["jet"](np.linspace(1.0, 0.0, rows))[:, :3]
        strip = np.repeat((ramp * 255).astype(np.uint8)[:, None, :], right - left, axis=1)
        self.bar_photo = ImageTk.PhotoImage(Image.fromarray(strip))
        self.create_image(left, top, image=self.bar_photo, anchor="nw")
        self.create_text(w - px(28), px(32) + px(7), text="Cao", fill="white", font=self.gui.f_cb, anchor="e")
        self.create_text(w - px(28), h - px(28) - px(7), text="Thấp", fill="white", font=self.gui.f_cb, anchor="e")


class DiagCard(tk.Canvas):

    def __init__(self, gui, parent):
        super().__init__(parent, bg=BG, highlightthickness=0, bd=0, width=1, height=gui.px(150))
        self.gui = gui
        self.name = "—"
        self.color = IDLE
        self.idle = True
        self.bind("<Configure>", lambda _e: self.redraw())

    def set_value(self, name, color, idle=False):
        self.name, self.color, self.idle = name, color, idle
        self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4:
            return
        gui = self.gui
        px = gui.px
        stripe = px(6)
        round_rect(self, 0, 0, w - 1, h - 1, px(10), fill=self.color, outline=self.color)
        round_rect(self, stripe, 0, w - 1, h - 1, px(6), fill=CARD, outline=CARD)
        self.create_rectangle(w / 2.0, 0, w - 1 - px(10), h, fill=CARD, outline=CARD)
        x = stripe + px(16)
        label_h = gui.f_label.metrics("linespace")
        name_h = gui.f_name.metrics("linespace")
        gap = px(4)
        top = (h - (label_h + gap + name_h)) / 2.0
        self.create_text(x + px(2), top + px(1), text="Bệnh mắt", fill=MUTED, font=gui.f_label, anchor="nw")
        self.create_text(x, top + label_h + gap, text=self.name,
                         fill=EMPTY_ICON if self.idle else INK, font=gui.f_name, anchor="nw")


class ScoreCard(tk.Canvas):

    def __init__(self, gui, parent):
        super().__init__(parent, bg=BG, highlightthickness=0, bd=0, width=1, height=gui.px(150))
        self.gui = gui
        self.data = {1: None, 2: None}
        self.color = IDLE
        self.bind("<Configure>", lambda _e: self.redraw())

    def clear(self):
        self.data = {1: None, 2: None}
        self.color = IDLE
        self.redraw()

    def show(self, data1, data2, color):
        self.data = {1: data1, 2: data2}
        self.color = color
        self.redraw()

    def redraw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 4:
            return
        gui = self.gui
        px = gui.px
        round_rect(self, 0, 0, w - 1, h - 1, px(10), fill=CARD, outline=CARD)
        pad, col_gap = px(16), px(22)
        col_w = (w - 2 * pad - col_gap) / 2.0
        row_h, head_h = px(16), px(17)
        block = head_h + 5 * row_h
        top = (h - block) / 2.0 - px(2.5)
        for index, source in enumerate((1, 2)):
            x0 = pad + index * (col_w + col_gap)
            self.create_text(x0 + px(1), top + px(8.5), text="CNN %d" % source, fill=MUTED, font=gui.f_head, anchor="w")
            data = self.data[source]
            for i, name in enumerate(CLASS_NAMES_VI[source]):
                cy = top + head_h + i * row_h + row_h / 2.0
                is_pred = data is not None and data[1] == i
                self.create_text(x0, cy, text=name, fill=INK,
                                 font=gui.f_row_bold if is_pred else gui.f_row, anchor="w")
                bx0, bx1 = x0 + px(128) + px(6), x0 + col_w - px(24) - px(6)
                self._bar(bx0, bx1, cy, px(6), 0 if data is None else data[0][i], is_pred)
                self.create_text(x0 + col_w, cy, text="–" if data is None else str(data[0][i]),
                                 fill=MUTED, font=gui.f_value, anchor="e")

    def _bar(self, x0, x1, cy, thick, value, is_pred):
        self.create_line(x0 + thick / 2.0, cy + 1, x1 - thick / 2.0, cy + 1, fill=TRACK, width=thick, capstyle="round")
        fraction = max(0.0, min(1.0, value / 255.0))
        end = x0 + (x1 - x0) * fraction
        if end - x0 >= thick:
            color = self.color if is_pred else BAR
            self.create_line(x0 + thick / 2.0, cy + 1, end - thick / 2.0, cy + 1, fill=color, width=thick, capstyle="round")


class HostGui:
    def __init__(self, root, module_dir, port_name=DEFAULT_PORT):
        self.root = root
        self.module_dir = module_dir
        self.port_name = port_name
        self.port = None
        self.busy = False
        self.open_after_connect = False
        self.events = queue.Queue()
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96.0)

        root.title("Chẩn đoán bệnh võng mạc")
        root.configure(bg=BG)
        root.geometry("%dx%d" % (self.px(1100), self.px(700)))
        root.minsize(self.px(900), self.px(600))
        self._init_fonts()
        self._build_header()
        self._build_body()

        self._set_connection("off")
        self._show_empty()
        self._update_buttons()
        root.bind("<Control-o>", lambda _e: self._on_button())
        root.after(100, self._poll_events)
        root.after(300, lambda: self.toggle_connect(auto=True))
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    def px(self, value):
        return int(round(value * self.scale))

    def _init_fonts(self):
        families = set(tkfont.families(self.root))
        base = "Segoe UI" if "Segoe UI" in families else ("Inter" if "Inter" in families else "Helvetica")
        semi = "Segoe UI Semibold" if "Segoe UI Semibold" in families else base
        semi_weight = "normal" if semi != base else "bold"
        px = self.px

        def font(size, bold=False, family=None, weight=None):
            return tkfont.Font(family=family or base, size=-px(size),
                               weight=weight or ("bold" if bold else "normal"))

        self.f_title = font(17, family=semi, weight=semi_weight)
        self.f_com = font(12)
        self.f_button = font(14, bold=True)
        self.f_tag = font(12)
        self.f_message = font(15)
        self.f_plus = font(30)
        self.f_cb = font(10)
        self.f_label = font(14, bold=True)
        self.f_name = font(30, bold=True)
        self.f_head = font(11, bold=True)
        self.f_row = font(11)
        self.f_row_bold = font(11, bold=True)
        self.f_value = font(11, bold=True)

    def _build_header(self):
        px = self.px
        header = tk.Frame(self.root, bg=HEADER_BG, height=px(52))
        header.pack(side="top", fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="Chẩn đoán bệnh võng mạc", bg=HEADER_BG, fg="white",
                 font=self.f_title, padx=0, pady=0, bd=0).pack(side="left", padx=(px(19), 0))

        self.button = FlatButton(self, header, "Chọn ảnh", self._on_button)
        self.button.pack(side="right", padx=(px(13), px(20)))
        self.conn_label = tk.Label(header, text=self.port_name, bg=HEADER_BG, fg=HEADER_TEXT, font=self.f_com,
                                   padx=0, pady=0, bd=0)
        self.conn_label.pack(side="right", pady=(px(2), 0))
        self.led = tk.Canvas(header, width=px(9), height=px(9), bg=HEADER_BG, highlightthickness=0, bd=0)
        self.led.pack(side="right", padx=(0, px(15)))
        self.led_dot = self.led.create_oval(0, 0, px(9) - 1, px(9) - 1, fill=DOT["off"], outline=DOT["off"])

    def _build_body(self):
        px = self.px
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1, uniform="half")
        body.columnconfigure(1, weight=1, uniform="half")
        body.rowconfigure(0, weight=1)

        self.panel_raw = ImagePanel(self, body, "Ảnh gốc")
        self.panel_raw.grid(row=0, column=0, sticky="nsew", padx=(px(18), px(7)), pady=(px(14), px(14)))
        self.panel_cam = ImagePanel(self, body, "LayerCAM", with_colorbar=True)
        self.panel_cam.grid(row=0, column=1, sticky="nsew", padx=(px(7), px(18)), pady=(px(14), px(14)))

        strip = tk.Frame(body, bg=BG)
        strip.grid(row=1, column=0, columnspan=2, sticky="ew", padx=px(18), pady=(0, px(30)))
        strip.columnconfigure(0, weight=448, uniform="strip")
        strip.columnconfigure(1, weight=602, uniform="strip")
        self.diag = DiagCard(self, strip)
        self.diag.grid(row=0, column=0, sticky="nsew", padx=(0, px(7)))
        self.score = ScoreCard(self, strip)
        self.score.grid(row=0, column=1, sticky="nsew", padx=(px(7), 0))

    def _set_connection(self, state):
        self.led.itemconfigure(self.led_dot, fill=DOT[state], outline=DOT[state])

    def _set_busy(self, flag):
        self.busy = flag
        self._update_buttons()

    def _update_buttons(self):
        self.button.configure_button(text="Chọn ảnh", enabled=not self.busy)

    def _on_button(self):
        if self.busy:
            return
        if self.port is None:
            self.open_after_connect = True
            self.toggle_connect()
            return
        self.choose_and_diagnose()

    def toggle_connect(self, auto=False):
        if self.busy or self.port is not None:
            return
        try:
            self.port = serial.Serial(self.port_name, DEFAULT_BAUD,
                                      bytesize=8, parity=serial.PARITY_NONE, stopbits=1, timeout=0.2)
        except (serial.SerialException, ValueError) as exc:
            self.open_after_connect = False
            self._set_connection("error")
            if not auto:
                messagebox.showerror("Lỗi mở cổng", str(exc))
            return
        self._set_connection("wait")
        self._set_busy(True)
        threading.Thread(target=self._wait_ready_worker, args=(self.port,), daemon=True).start()

    def _wait_ready_worker(self, port):
        try:
            wait_ready(port, 5.0)
            self.events.put(("conn", "on"))
        except Exception as exc:
            self.events.put(("conn", "error"))
            self.events.put(("error", str(exc)))
        self.events.put(("idle", None))

    def choose_and_diagnose(self):
        if self.port is None or self.busy:
            return
        path = filedialog.askopenfilename(
            title="Chọn ảnh đáy mắt",
            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("Tất cả", "*.*")])
        if not path:
            return
        self.diag.set_value("—", IDLE, idle=True)
        self.score.clear()
        try:
            self.panel_raw.set_image(load_preview(path))
        except OSError:
            self.panel_raw.set_empty("Không đọc được ảnh", icon=False)
        self.panel_cam.set_message("Đang xử lý...")
        self._set_busy(True)
        threading.Thread(target=self._send_worker,
                         args=(self.port, path, DEFAULT_CAM_LOW, DEFAULT_CAM_HIGH), daemon=True).start()

    def _send_worker(self, port, path, cam_low, cam_high):
        try:
            image = load_image_64(path, self.module_dir)
            result = run_image(port, image.tobytes(), 5.0)
            result["path"] = path
            result["left"] = result["right"] = None
            result["warning"] = ""
            if result["cam_flag"] == 1:
                try:
                    crop, rgba = build_heatmap_view(path, result["cam_u8"], self.module_dir, cam_low, cam_high)
                    result["left"], result["right"] = to_display_images(crop, rgba)
                except ImportError as exc:
                    result["warning"] = "Không vẽ được LayerCAM (thiếu module: %s)" % exc
            self.events.put(("result", result))
        except Exception as exc:
            self.events.put(("error", str(exc)))
        self.events.put(("idle", None))

    def _poll_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "conn":
                    self._set_connection(payload)
                elif kind == "error":
                    self.open_after_connect = False
                    messagebox.showerror("Lỗi", payload)
                elif kind == "result":
                    self._show_result(payload)
                elif kind == "idle":
                    self._set_busy(False)
                    if self.open_after_connect and self.port is not None:
                        self.open_after_connect = False
                        self.choose_and_diagnose()
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def _show_empty(self):
        self.panel_raw.set_empty("Chọn ảnh để bắt đầu")
        self.panel_cam.set_empty("", icon=False)
        self.diag.set_value("—", IDLE, idle=True)
        self.score.clear()

    def _show_result(self, result):
        source = result["final_source"]
        final_class = result["final_class"]
        level = severity_of(source, final_class)
        color = SEVERITY_COLOR[level]
        self.diag.set_value(short_name(disease_name(source, final_class)), color)

        pred1 = final_class if source == 1 else UNKNOWN_INDEX
        data1 = (result["logits_cnn1"], pred1)
        if source == 1:
            data2 = None
        else:
            data2 = (result["logits_cnn2"], final_class if source == 2 else UNKNOWN_INDEX)
        self.score.show(data1, data2, color)

        if result["left"] is not None:
            self.panel_raw.set_image(result["left"])
            self.panel_cam.set_image(result["right"])
        else:
            try:
                self.panel_raw.set_image(load_preview(result["path"]))
            except OSError:
                pass
            self.panel_cam.set_message(result["warning"] or "Không có LayerCAM")

    def _on_close(self):
        if self.port is not None:
            self.port.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=DEFAULT_PORT, help="cổng COM của FPGA (mặc định COM4)")
    parser.add_argument("--module-dir", default=".", help="thư mục chứa CNN_Search_BN.py và cam_best_cnn_v3.py (heatmap theo host_cascade.py mới: lọc cụm cam-low/cam-high)")
    args = parser.parse_args()
    module_dir = os.path.abspath(args.module_dir)

    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    root = tk.Tk()
    HostGui(root, module_dir, args.port)
    root.mainloop()


if __name__ == "__main__":
    main()
