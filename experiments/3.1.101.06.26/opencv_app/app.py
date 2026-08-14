import os
import sys
import subprocess
from datetime import datetime

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

import tkinter as tk
from tkinter import filedialog, ttk
from tkinter import font as tkfont

from PIL import Image, ImageTk

APP_TITLE = "OpenCV Layers App"
OUTPUT_DIR = "output"


class App:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1600x980")
        self.root.configure(bg="#101010")

        self.image_path = None
        self.source_stem = "image"
        self.original_bgr = None
        self.current_render_bgr = None
        self.current_layer_name = "original"
        self.tk_img = None

        self.ocr_cache = None
        self.last_svg_content = None
        self.last_svg_path = None

        self.layer_var = tk.StringVar(value="decode")
        self.obscure_mode = tk.StringVar(value="black")

        self.conf_var = tk.IntVar(value=10)
        self.line_kernel_var = tk.IntVar(value=31)
        self.line_min_area_var = tk.IntVar(value=500)
        self.letter_min_area_var = tk.IntVar(value=20)
        self.pixel_block_var = tk.IntVar(value=12)

        self.setup_fonts()
        self.build_ui()
        self.bind_shortcuts()

    def setup_fonts(self):
        default_font = tkfont.nametofont("TkDefaultFont")
        default_font.configure(family="Helvetica", size=12)

        text_font = tkfont.nametofont("TkTextFont")
        text_font.configure(family="Helvetica", size=12)

        fixed_font = tkfont.nametofont("TkFixedFont")
        fixed_font.configure(family="Menlo", size=12)

        self.root.option_add("*Font", default_font)

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TCombobox", padding=4)
        style.configure("TButton", padding=6)

    def bind_shortcuts(self):
        for seq in ("<Control-o>", "<Command-o>"):
            self.root.bind(seq, lambda e: self.load_image())

        for seq in ("<Control-r>", "<Command-r>"):
            self.root.bind(seq, lambda e: self.run_layer())

        for seq in ("<Control-s>", "<Command-s>"):
            self.root.bind(seq, lambda e: self.save_current_png())

        for seq in ("<Control-Shift-S>", "<Command-Shift-S>"):
            self.root.bind(seq, lambda e: self.save_last_svg())

    def build_ui(self):
        top = tk.Frame(self.root, bg="#101010")
        top.pack(fill="x", padx=18, pady=16)

        tk.Button(
            top,
            text="Load image",
            command=self.load_image,
            bg="#f2f2f2",
            fg="#111111",
            activebackground="#dddddd",
            activeforeground="#111111",
            relief="flat",
            padx=12,
            pady=8
        ).pack(side="left")

        tk.Button(
            top,
            text="Run layer",
            command=self.run_layer,
            bg="#2a2a2a",
            fg="white",
            activebackground="#3a3a3a",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=8
        ).pack(side="left", padx=8)

        tk.Button(
            top,
            text="Save PNG",
            command=self.save_current_png,
            bg="#2a2a2a",
            fg="white",
            activebackground="#3a3a3a",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=8
        ).pack(side="left", padx=8)

        tk.Button(
            top,
            text="Save SVG",
            command=self.save_last_svg,
            bg="#2a2a2a",
            fg="white",
            activebackground="#3a3a3a",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=8
        ).pack(side="left", padx=8)

        tk.Button(
            top,
            text="Open output folder",
            command=self.open_output_folder,
            bg="#2a2a2a",
            fg="white",
            activebackground="#3a3a3a",
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=8
        ).pack(side="left", padx=8)

        self.layer_combo = ttk.Combobox(
            top,
            textvariable=self.layer_var,
            values=["decode", "obscure", "lines", "boxes", "letters", "outline", "merge", "svg"],
            state="readonly",
            width=18
        )
        self.layer_combo.pack(side="left", padx=12)

        controls = tk.Frame(self.root, bg="#101010")
        controls.pack(fill="x", padx=18)

        self.add_control(controls, "Obscure mode", self.obscure_mode, ["black", "blur", "pixel"])
        self.add_scale(controls, "Confidence threshold", self.conf_var, 0, 100)
        self.add_scale(controls, "Line kernel", self.line_kernel_var, 5, 81)
        self.add_scale(controls, "Line min area", self.line_min_area_var, 50, 3000)
        self.add_scale(controls, "Letter min area", self.letter_min_area_var, 5, 500)
        self.add_scale(controls, "Pixel block", self.pixel_block_var, 4, 24)

        main = tk.Frame(self.root, bg="#101010")
        main.pack(fill="both", expand=True, padx=18, pady=18)

        left = tk.Frame(main, bg="#101010")
        left.pack(side="left", fill="both", expand=True)

        right = tk.Frame(main, bg="#101010", width=400)
        right.pack(side="right", fill="y")

        self.canvas = tk.Canvas(left, bg="#222222", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.canvas.bind("<Configure>", self.on_canvas_resize)

        tk.Label(right, text="OCR text", bg="#101010", fg="white", anchor="w").pack(fill="x")
        self.text_box = tk.Text(
            right,
            wrap="word",
            height=28,
            bg="#181818",
            fg="white",
            insertbackground="white",
            relief="flat",
            padx=10,
            pady=10
        )
        self.text_box.pack(fill="both", expand=True, pady=(8, 0))

        tk.Label(right, text="Status", bg="#101010", fg="white", anchor="w").pack(fill="x", pady=(16, 0))
        self.status = tk.Label(
            right,
            text="Load an image to begin.",
            bg="#101010",
            fg="#cfcfcf",
            justify="left",
            wraplength=360,
            anchor="nw"
        )
        self.status.pack(anchor="w", fill="x", pady=(6, 0))

        tk.Label(
            right,
            text="Shortcuts: Ctrl/Cmd+O load, Ctrl/Cmd+R run, Ctrl/Cmd+S save PNG, Ctrl/Cmd+Shift+S save SVG",
            bg="#101010",
            fg="#999999",
            justify="left",
            wraplength=360
        ).pack(anchor="w", pady=(16, 0))

    def add_control(self, parent, label, variable, values):
        frame = tk.Frame(parent, bg="#101010")
        frame.pack(fill="x", pady=(10, 0))

        tk.Label(frame, text=label, bg="#101010", fg="white").pack(anchor="w")
        ttk.Combobox(frame, textvariable=variable, values=values, state="readonly", width=18).pack(anchor="w", pady=(4, 0))

    def add_scale(self, parent, label, variable, from_, to):
        frame = tk.Frame(parent, bg="#101010")
        frame.pack(fill="x", pady=(10, 0))

        tk.Label(frame, text=label, bg="#101010", fg="white").pack(anchor="w")
        tk.Scale(
            frame,
            from_=from_,
            to=to,
            orient="horizontal",
            variable=variable,
            bg="#101010",
            fg="white",
            highlightthickness=0,
            troughcolor="#3a3a3a",
            activebackground="#aaaaaa",
            length=320
        ).pack(anchor="w", pady=(4, 0))

    def set_status(self, text):
        self.status.config(text=text)
        self.root.update_idletasks()

    def ensure_output_dir(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    def timestamp(self):
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def unique_path(self, suffix, ext):
        self.ensure_output_dir()
        return os.path.join(OUTPUT_DIR, f"{self.source_stem}_{suffix}_{self.timestamp()}{ext}")

    def open_output_folder(self):
        self.ensure_output_dir()
        path = os.path.abspath(OUTPUT_DIR)

        try:
            if sys.platform.startswith("darwin"):
                subprocess.run(["open", path], check=False)
            elif sys.platform.startswith("win"):
                os.startfile(path)
            else:
                subprocess.run(["xdg-open", path], check=False)
            self.set_status(f"Opened output folder: {path}")
        except Exception as e:
            self.set_status(f"Could not open output folder: {e}")

    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.JPG *.PNG *.JPEG *.WEBP")]
        )
        if not path:
            return

        self.image_path = path
        self.source_stem = os.path.splitext(os.path.basename(path))[0]
        self.original_bgr = cv2.imread(path)
        self.current_render_bgr = None
        self.current_layer_name = "original"
        self.ocr_cache = None
        self.last_svg_content = None
        self.last_svg_path = None

        if self.original_bgr is None:
            self.set_status("Error loading image.")
            return

        self.text_box.delete("1.0", "end")
        self.show_bgr(self.original_bgr)
        self.set_status(f"Loaded: {os.path.basename(path)}")

    def on_canvas_resize(self, event):
        if self.current_render_bgr is not None:
            self.show_bgr(self.current_render_bgr)

    def show_bgr(self, bgr):
        self.current_render_bgr = bgr.copy()

        canvas_width = max(50, self.canvas.winfo_width())
        canvas_height = max(50, self.canvas.winfo_height())

        h, w = bgr.shape[:2]
        scale = min(canvas_width / w, canvas_height / h)

        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)

        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas.delete("all")

        x_center = canvas_width // 2
        y_center = canvas_height // 2
        self.canvas.create_image(x_center, y_center, anchor="center", image=self.tk_img)

    def preprocess_ocr(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        thr = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            11
        )
        return thr

    def preprocess_lines(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            15
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.line_kernel_var.get(), 5))
        dilated = cv2.dilate(binary, kernel, iterations=1)
        return binary, dilated

    def preprocess_letters(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        return binary

    def get_ocr_data(self):
        if self.ocr_cache is not None:
            return self.ocr_cache

        proc = self.preprocess_ocr(self.original_bgr)
        data = pytesseract.image_to_data(
            proc,
            output_type=Output.DICT,
            lang="ita+eng",
            config="--oem 3 --psm 6"
        )
        self.ocr_cache = data
        return data

    def get_boxes(self):
        data = self.get_ocr_data()
        boxes = []

        for i in range(len(data["text"])):
            txt = data["text"][i].strip()

            try:
                conf = float(data["conf"][i])
            except:
                conf = -1

            if txt and conf >= self.conf_var.get():
                x = data["left"][i]
                y = data["top"][i]
                w = data["width"][i]
                h = data["height"][i]
                boxes.append((x, y, w, h, txt, conf))

        return boxes

    def run_layer(self):
        if self.original_bgr is None:
            self.set_status("Please load an image first.")
            return

        layer = self.layer_var.get()
        self.set_status(f"Running layer: {layer}")

        if layer == "decode":
            self.run_decode()
        elif layer == "obscure":
            self.run_obscure()
        elif layer == "lines":
            self.run_lines()
        elif layer == "boxes":
            self.run_boxes()
        elif layer == "letters":
            self.run_letters()
        elif layer == "outline":
            self.run_outline()
        elif layer == "merge":
            self.run_merge()
        elif layer == "svg":
            self.run_svg()
        else:
            self.set_status("Unknown layer.")

    def run_decode(self):
        data = self.get_ocr_data()
        words = []

        for i in range(len(data["text"])):
            txt = data["text"][i].strip()

            try:
                conf = float(data["conf"][i])
            except:
                conf = -1

            if txt and conf >= self.conf_var.get():
                words.append(txt)

        text = " ".join(words).strip()
        self.text_box.delete("1.0", "end")
        self.text_box.insert("end", text if text else "No text recognized.")
        self.show_bgr(self.original_bgr)
        self.current_layer_name = "decode"
        self.set_status(f"Decode completed. Words: {len(words)}")

    def run_obscure(self):
        out = self.original_bgr.copy()
        boxes = self.get_boxes()

        for x, y, w, h, _, _ in boxes:
            roi = out[y:y+h, x:x+w]
            mode = self.obscure_mode.get()

            if mode == "black":
                out[y:y+h, x:x+w] = 0
            elif mode == "blur":
                out[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (51, 51), 30)
            elif mode == "pixel":
                block = self.pixel_block_var.get()
                small = cv2.resize(
                    roi,
                    (max(1, w // block), max(1, h // block)),
                    interpolation=cv2.INTER_LINEAR
                )
                out[y:y+h, x:x+w] = cv2.resize(
                    small,
                    (w, h),
                    interpolation=cv2.INTER_NEAREST
                )

        self.show_bgr(out)
        self.current_layer_name = "obscure"
        self.set_status(f"Obscure completed. Boxes obscured: {len(boxes)}")

    def run_lines(self):
        _, dilated = self.preprocess_lines(self.original_bgr)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        out = self.original_bgr.copy()
        count = 0

        for c in contours:
            area = cv2.contourArea(c)
            if area < self.line_min_area_var.get():
                continue

            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 2)
            count += 1

        self.show_bgr(out)
        self.current_layer_name = "lines"
        self.set_status(f"Lines completed. Blocks or lines found: {count}")

    def run_boxes(self):
        out = self.original_bgr.copy()
        boxes = self.get_boxes()

        for x, y, w, h, _, _ in boxes:
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)

        self.show_bgr(out)
        self.current_layer_name = "boxes"
        self.set_status(f"Boxes completed. Boxes found: {len(boxes)}")

    def run_letters(self):
        binary = self.preprocess_letters(self.original_bgr)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        out = self.original_bgr.copy()
        count = 0

        for c in contours:
            area = cv2.contourArea(c)
            if area < self.letter_min_area_var.get():
                continue

            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 255), 2)
            count += 1

        self.show_bgr(out)
        self.current_layer_name = "letters"
        self.set_status(f"Letters completed. Small contours found: {count}")

    def run_outline(self):
        _, dilated = self.preprocess_lines(self.original_bgr)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        out = np.zeros_like(self.original_bgr)
        count = 0

        for c in contours:
            if cv2.contourArea(c) < self.line_min_area_var.get():
                continue
            cv2.drawContours(out, [c], -1, (255, 255, 255), 2)
            count += 1

        self.show_bgr(out)
        self.current_layer_name = "outline"
        self.set_status(f"Outline completed. Contours: {count}")

    def run_merge(self):
        binary = self.preprocess_letters(self.original_bgr)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.line_kernel_var.get(), 7))
        merged = cv2.dilate(binary, kernel, iterations=1)
        merged_bgr = cv2.cvtColor(merged, cv2.COLOR_GRAY2BGR)

        self.show_bgr(merged_bgr)
        self.current_layer_name = "merge"
        self.set_status("Merge completed. Text merged into a binary mass.")

    def run_svg(self):
        _, dilated = self.preprocess_lines(self.original_bgr)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h, w = self.original_bgr.shape[:2]
        svg_parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<rect width="100%" height="100%" fill="white"/>'
        ]

        preview = np.zeros_like(self.original_bgr)
        count = 0

        for c in contours:
            if cv2.contourArea(c) < self.line_min_area_var.get():
                continue

            approx = cv2.approxPolyDP(c, 2.0, True)
            pts = approx.reshape(-1, 2)

            if len(pts) < 3:
                continue

            d = f"M {pts[0][0]} {pts[0][1]}"
            for x, y in pts[1:]:
                d += f" L {x} {y}"
            d += " Z"

            svg_parts.append(
                f'<path d="{d}" fill="none" stroke="black" stroke-width="1" vector-effect="non-scaling-stroke"/>'
            )
            cv2.drawContours(preview, [c], -1, (255, 255, 255), 2)
            count += 1

        svg_parts.append("</svg>")
        svg = "\n".join(svg_parts)

        self.last_svg_content = svg
        self.show_bgr(preview)
        self.current_layer_name = "svg"

        svg_path = self.unique_path("outline", ".svg")
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg)
        self.last_svg_path = svg_path

        self.set_status(f"SVG completed. Saved as: {svg_path}. Contours: {count}")

    def save_current_png(self):
        if self.current_render_bgr is None:
            self.set_status("Nothing to save yet. Run a layer first.")
            return

        path = self.unique_path(self.current_layer_name, ".png")
        cv2.imwrite(path, self.current_render_bgr)
        self.set_status(f"PNG saved: {path}")

    def save_last_svg(self):
        if not self.last_svg_content:
            self.set_status("No SVG available yet. Run the SVG layer first.")
            return

        path = self.unique_path("outline", ".svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.last_svg_content)

        self.last_svg_path = path
        self.set_status(f"SVG saved: {path}")


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
