"""Open microscopy TIFFs in a native desktop window."""

import argparse
import json
import math
from pathlib import Path
from queue import Empty, Queue
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Thread
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk

from PIL import Image, ImageChops, ImageDraw, ImageTk

from .render import DEFAULT_PERCENTILES, auto_bounds, draw_scale, fiji_bounds, mask_missing_pixels, render_frame, scale_defaults
from .recordings import Recording, RecordingSource


PRESETS = {"Grayscale": "#ffffff", "Red": "#ff0000", "Green": "#00ff00",
           "Blue": "#4080ff", "Cyan": "#00ffff", "Magenta": "#ff00ff", "Amber": "#ffbf40"}


def switch_icon(root, enabled):
    image = Image.new("RGBA", (144, 80))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((2, 2, 141, 77), radius=38, fill="#34744e" if enabled else "#737373")
    left = 70 if enabled else 10
    draw.ellipse((left, 10, left + 60, 69), fill="white")
    return ImageTk.PhotoImage(image.resize((36, 20), Image.Resampling.LANCZOS), master=root)


def read_recording(recording, channels, requests, events, cancelled):
    try:
        source = RecordingSource(recording, channels)
        try:
            source.load_metadata()
            # Validate ordinal channel pairing before showing an overlay.
            preindex = len(channels) > 1 and source.timeline is None
            if preindex:
                count = source.index(cancelled)
            if cancelled.is_set():
                return
            first = source.read(1)
            events.put(("first", (first, source.spacing, source.calibration)))
            if not preindex:
                count = source.index(cancelled)
            events.put(("count", count))
            while not cancelled.is_set() and (page := requests.get()) is not None:
                try:
                    events.put(("page", (page, source.read(page))))
                except Exception as error:
                    events.put(("error", str(error)))
        finally:
            source.close()
    except Exception as error:
        events.put(("error", str(error)))


class Viewer:
    def __init__(self, root, *, panel=None, controls=None):
        self.root = root
        host = panel if panel is not None else root
        if panel is None:
            root.title("Neuro Image Viewer")
            root.geometry("1000x700")
        host.columnconfigure(0, weight=1)
        host.rowconfigure(1, weight=1)
        self.cancelled = Event()
        self.recording = None
        self.planes = {}
        self.refs = {}
        self.layer_styles = {}
        self.channel_tools = {}
        self.visible_channels = set()
        self.editing = False
        self.workspace_panel = panel is not None
        self.channel = tk.StringVar()
        self.current_channel = ""
        self.loading_style = False
        self.requests = self.events = self.frame = self.rendered = self.settings = None
        self.path = self.spacing = self.calibration = None
        self.draw_job = self.photo = None
        self.preview_source = None
        self.unannotated = None
        self.scale_pending = False
        self.preview_origin = None
        self.preview_progress = 1.
        self.page = self.count = 0
        self.busy = False

        header = ttk.Frame(host, padding=(12, 8))
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        if panel is None:
            ttk.Button(header, text="Open TIFF…", command=self.choose_file).pack(side="left")
        self.title = ttk.Label(header, text="Neuro Image Viewer", font="TkHeadingFont", padding=(4, 0))
        self.title.pack(side="left")
        self.canvas = tk.Canvas(host, width=200, height=200, background="#242424", highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=(12, 0))
        self.image_item = self.canvas.create_image(0, 0)
        self.caption = self.canvas.create_text(12, 14, anchor="w", fill="#e4e4e4", font="TkSmallCaptionFont")
        self.empty_hint = self.canvas.create_text(0, 0, fill="#b7b7b7")
        self.canvas.bind("<Configure>", lambda event: self.preview())
        self.side = ttk.Frame(controls if controls is not None else root, padding=(14, 2))
        if controls is None:
            self.side.grid(row=1, column=1, sticky="ns")
        else:
            self.side.grid(row=0, column=0, sticky="new")
        self.vars = {}
        self.display_sliders = {}
        self.row = 0
        self.section("Display")
        self.layer_row = ttk.Frame(self.side)
        self.layer_row.grid(row=self.row, columnspan=2, sticky="ew")
        self.layer_row.grid_remove()
        self.row += 1
        ttk.Label(self.layer_row, text="Edit channel").pack(side="left")
        self.layer_menu = ttk.Combobox(self.layer_row, textvariable=self.channel, state="readonly", width=12)
        self.layer_menu.pack(side="right")
        self.layer_menu.bind("<<ComboboxSelected>>", lambda event: self.activate_layer(self.channel.get()))
        self.field("preset", "Image color", "Grayscale", list(PRESETS) + ["Custom…"])
        self.vars["preset"].trace_add("write", self.choose_lut)
        self.image_color = "#ffffff"
        self.bar_color = "#ffffff"
        self.slider_field("black", "Black point", 0, 0, 1)
        self.slider_field("white", "White point", 1, 0, 1)
        self.slider_field("gamma", "Gamma", 1, 0.1, 4)
        self.method = tk.StringVar(value="Percentile")
        self.method_menu = ttk.Combobox(self.side, textvariable=self.method, state="readonly",
                                        values=("Percentile", "Fiji Auto"))
        self.method_menu.grid(row=self.row, column=1, sticky="ew")
        self.method_menu.bind("<<ComboboxSelected>>", self.select_contrast_method)
        ttk.Button(self.side, text="Auto contrast", command=self.auto_contrast).grid(
            row=self.row, column=0, sticky="ew")
        self.row += 1
        self.percentiles = DEFAULT_PERCENTILES
        self.percentile_panel = ttk.Frame(self.side)
        self.percentile_panel.grid(row=self.row, columnspan=2, sticky="ew")
        self.row += 1
        self.percentile_inputs = []
        for column, (label, default) in enumerate(zip(("Black percentile", "White percentile"), self.percentiles)):
            value = tk.StringVar(value=f"{default:g}")
            self.percentile_inputs.append(value)
            ttk.Label(self.percentile_panel, text=label).grid(row=0, column=column, sticky="w")
            control = ttk.Spinbox(self.percentile_panel, textvariable=value, width=9,
                                  from_=0, to=100, increment=0.1)
            control.grid(row=1, column=column, sticky="ew", padx=(0, 4))
            self.percentile_panel.columnconfigure(column, weight=1)
            value.trace_add("write", self.edit_percentiles)
        self.percentile_error = ttk.Label(self.percentile_panel, foreground="#a33120", wraplength=280)
        self.auto_info = {}
        self.fiji_divisor = 0
        self.section("Scale bar")
        self.bar_on = tk.BooleanVar(value=False)
        self.switch_off, self.switch_on = (switch_icon(root, on) for on in (False, True))
        style = ttk.Style(root)
        style.layout("ScaleSwitch.TCheckbutton", style.layout("Toolbutton"))
        self.scale_switch = ttk.Checkbutton(self.side, text="Show scale bar", variable=self.bar_on,
                                           style="ScaleSwitch.TCheckbutton", compound="left", takefocus=True,
                                           image=(self.switch_off, "selected", self.switch_on),
                                           command=self.schedule_draw)
        self.scale_switch.grid(row=self.row, columnspan=2, sticky="w")
        self.row += 1
        self.field("spacing", "Pixel size (µm/px)", "")
        self.field("length", "Length (µm)", "100")
        self.field("position", "Corner", "bottom-right",
                   ["bottom-right", "bottom-left", "top-right", "top-left"])
        self.field("thickness", "Thickness (px)", "2")
        self.field("size", "Label size (px)", "15")
        self.field("weight", "Label weight", "Semibold", ["Regular", "Medium", "Semibold", "Bold"])
        self.bar_button = self.action("Bar color…", self.choose_bar_color)
        self.action("Auto scale bar", self.auto_scale_bar)
        self.export_buttons = []
        if not self.workspace_panel:
            self.section("Export overlay")
            self.png = self.action("Save PNG…", lambda: self.save(".png"))
            self.json = self.action("Save settings…", lambda: self.save(".json"))
            self.export_buttons = [self.png, self.json]
        self.enable_export(False)

        nav = ttk.Frame(host, padding=(12, 6))
        nav.grid(row=2, column=0, sticky="ew")
        nav.columnconfigure(4, weight=1)
        ttk.Label(nav, text="Page").grid(row=0, column=0)
        self.number = tk.StringVar(value="1")
        self.spin = ttk.Spinbox(nav, from_=1, to=1, width=7, textvariable=self.number,
                                command=self.go_to_page)
        self.spin.grid(row=0, column=1)
        self.spin.bind("<Return>", lambda event: self.go_to_page())
        self.total = ttk.Label(nav, text="/ —", padding=(4, 0))
        self.total.grid(row=0, column=2)
        self.slider = ttk.Scale(nav, from_=1, to=1)
        self.slider.grid(row=0, column=4, sticky="ew", padx=8)
        self.slider.bind("<ButtonRelease-1>", lambda event: self.go_to_page(round(self.slider.get())))
        self.slider.bind("<KeyRelease>", lambda event: self.go_to_page(round(self.slider.get())))
        self.navigation()
        self.status = ttk.Label(host, wraplength=330, text="Choose a recording to begin.", padding=(12, 4))
        self.status.grid(row=3, column=0, columnspan=2, sticky="w")
        self.validation = ttk.Label(self.side, wraplength=220, foreground="#a33120")
        self.validation.grid(row=self.row, columnspan=2, sticky="w")
        if panel is None:
            root.bind("<Command-o>" if sys.platform == "darwin" else "<Control-o>",
                      lambda event: self.choose_file())
            root.protocol("WM_DELETE_WINDOW", self.close)
        self.fit_controls()
        root.after(40, self.poll)

    def fit_controls(self):
        if self.workspace_panel:
            return
        self.root.update_idletasks()
        self.root.minsize(680, max(600, self.root.winfo_reqheight()))

    def section(self, title):
        ttk.Label(self.side, text=title, font="TkHeadingFont").grid(
            row=self.row, columnspan=2, pady=(7, 3), sticky="w")
        self.row += 1

    def field(self, key, label, default, choices=None):
        value = self.vars[key] = tk.StringVar(value=default)
        ttk.Label(self.side, text=label).grid(row=self.row, column=0, sticky="w", padx=(0, 8))
        if choices:
            control = ttk.Combobox(self.side, textvariable=value, values=choices, state="readonly", width=12)
        else:
            control = ttk.Entry(self.side, textvariable=value, width=14)
        control.grid(row=self.row, column=1, pady=2, sticky="ew")
        value.trace_add("write", self.schedule_draw)
        self.row += 1

    def action(self, label, command):
        button = ttk.Button(self.side, text=label, command=command)
        button.grid(row=self.row, columnspan=2, sticky="ew")
        self.row += 1
        return button

    def slider_field(self, key, label, default, low, high):
        ttk.Label(self.side, text=label).grid(row=self.row, column=0, sticky="w", padx=(0, 8))
        controls = ttk.Frame(self.side)
        controls.grid(row=self.row, column=1, sticky="ew", pady=2)
        thumb = tk.DoubleVar(value=default)
        value = self.vars[key] = tk.StringVar(value=str(default))
        slider = ttk.Scale(controls, from_=low, to=high, length=125, variable=thumb)
        slider.pack(side="left", fill="x", expand=True)
        ttk.Entry(controls, width=9, textvariable=value).pack(side="left", padx=(4, 0))
        self.display_sliders[key] = slider

        def sync_entry(*_):
            if key in ("black", "white"):
                self.auto_info = {"method": "Manual"}
                self.fiji_divisor = 0
            try:
                number = float(value.get())
            except ValueError:
                number = math.nan
            if math.isfinite(number) and (key != "gamma" or number > 0):
                if number < float(slider.cget("from")):
                    slider.configure(from_=number)
                if number > float(slider.cget("to")):
                    slider.configure(to=number)
                thumb.set(number)
            self.schedule_draw()

        def drag(raw):
            number = float(format(float(raw), ".8g"))
            if key in ("black", "white"):
                other_key = "white" if key == "black" else "black"
                try:
                    other = float(self.vars[other_key].get())
                except ValueError:
                    other = math.nan
                if (key == "black" and number >= other) or (key == "white" and number <= other):
                    sync_entry()
                    return
            value.set(str(number))

        slider.configure(command=drag)
        value.trace_add("write", sync_entry)
        self.row += 1

    def choose_lut(self, *_):
        if self.loading_style:
            return
        choice = self.vars["preset"].get()
        if choice in PRESETS:
            self.image_color = PRESETS[choice]
        elif choice == "Custom…":
            selected = colorchooser.askcolor(self.image_color, parent=self.root)[1]
            if selected:
                self.image_color = selected
            else:
                previous = next((k for k, v in PRESETS.items() if v == self.image_color), "Custom…")
                self.vars["preset"].set(previous)

    def choose_bar_color(self):
        color = colorchooser.askcolor(self.bar_color, parent=self.root)[1]
        if color:
            self.bar_color = color
            self.schedule_draw()

    def auto_scale_bar(self):
        self.scale_pending = True
        self.schedule_draw()

    def choose_file(self):
        name = filedialog.askopenfilename(parent=self.root, filetypes=[
            ("TIFF images", "*.tif *.tiff *.TIF *.TIFF *.btf *.tf8"), ("All files", "*")])
        if name:
            self.open(Path(name))

    def open(self, path):
        self.show_recording(Recording(path.parent, path.name, {"Image": [(0, path)]}), ("Image",))

    def stop_reader(self):
        self.cancelled.set()
        if self.requests is not None:
            self.requests.put(None)
        self.events = self.requests = None

    def set_editing(self, editing):
        if self.editing == editing:
            return
        self.editing = editing
        if self.recording is None:
            return
        wanted = (self.current_channel,) if editing else tuple(sorted(self.visible_channels))
        if wanted and (not set(wanted).issubset(self.loaded_channels)
                       or (self.frame is None and not self.busy)):
            self.reload_channels(wanted)

    def reload_channels(self, channels):
        # A solo channel can still be read when its recording cannot be paired.
        visible, styles, tools = self.visible_channels, self.layer_styles, self.channel_tools
        if self.frame is not None:
            self.draw()
            tools[self.current_channel] = self.method.get(), self.percentiles, self.fiji_divisor
        self.show_recording(self.recording, channels)
        self.visible_channels, self.layer_styles, self.channel_tools = visible, styles, tools

    def show_recording(self, recording, channels):
        self.stop_reader()
        if recording != self.recording or self.frame is None:
            self.scale_pending = True
        self.cancelled = Event()
        self.recording = recording
        self.loaded_channels = tuple(channels)
        self.visible_channels = set(channels)
        self.channel_tools = {}
        self.current_channel = channels[0]
        self.channel.set(channels[0])
        self.layer_menu.configure(values=channels)
        if len(channels) > 1 and not self.workspace_panel:
            self.layer_row.grid()
        else:
            self.layer_row.grid_remove()
        self.planes, self.refs, self.layer_styles = {}, {}, {}
        self.requests, self.events = Queue(), Queue()
        self.path = recording.channels[channels[0]][0][1]
        self.fiji_divisor = 0
        self.page = self.count = 0
        self.frame = self.rendered = self.settings = self.unannotated = None
        self.busy = True
        self.enable_export(False)
        self.navigation()
        self.preview()
        self.title.configure(text=recording.name, wraplength=330)
        self.total.configure(text="/ …")
        self.validation.configure(text="")
        self.status.configure(text="Reading first page…")
        Thread(target=read_recording, args=(recording, channels, self.requests, self.events, self.cancelled),
               daemon=True).start()

    def poll(self):
        while self.events is not None:
            try:
                kind, payload = self.events.get_nowait()
            except Empty:
                break
            if kind == "first":
                (self.planes, self.refs), self.spacing, self.calibration = payload
                self.frame = self.planes[self.current_channel]
                restore_style = self.current_channel in self.layer_styles
                self.initialize_layers()
                self.page = 1
                self.busy = False
                height, width = self.frame.shape
                self.title.configure(text=f"{self.recording.name}  ·  {width} × {height}")
                if self.scale_pending:
                    self.vars["spacing"].set("" if self.spacing is None else str(self.spacing))
                self.status.configure(text="Indexing TIFF pages…")
                if not restore_style:
                    self.auto_contrast()
                self.schedule_draw()
            elif kind == "count":
                self.count = payload
                self.total.configure(text=f"/ {payload}")
                self.spin.configure(to=payload)
                self.slider.configure(to=max(2, payload))
                self.status.configure(text=self.calibration or "Enter the acquisition pixel size to use a scale bar.")
            elif kind == "page":
                self.page, (self.planes, self.refs) = payload
                self.frame = self.planes[self.current_channel]
                self.fiji_divisor = 0
                self.channel_tools = {ch: (method, ranks, 0) for ch, (method, ranks, _) in self.channel_tools.items()}
                self.busy = False
                self.status.configure(text="")
                self.schedule_draw()
            elif kind == "error":
                self.busy = False
                self.status.configure(text=payload)
                wanted = {self.current_channel} if self.editing else self.visible_channels
                if self.frame is None and wanted and wanted < set(self.loaded_channels):
                    self.reload_channels(tuple(ch for ch in self.loaded_channels if ch in wanted))
                    continue
                if not self.count:
                    self.total.configure(text="/ ?")
                if self.frame is not None:
                    self.schedule_draw()
            self.navigation()
        self.root.after(40, self.poll)

    def initialize_layers(self):
        palette = ("Red", "Green", "Blue", "Magenta", "Cyan", "Amber")
        for index, (name, plane) in enumerate(self.planes.items()):
            if name in self.layer_styles:
                continue
            low, high = auto_bounds(plane, *self.percentiles)
            if len(self.recording.channels) == 1:
                color = self.image_color
            else:
                slot = int(name[2:]) - 1 if name.startswith("Ch") and name[2:].isdigit() else index
                color = PRESETS[palette[slot % len(palette)]]
            self.channel_tools[name] = ("Percentile", self.percentiles, 0)
            self.layer_styles[name] = (
                {"black": low, "white": high, "gamma": 1., "color": color},
                {"method": "Percentile", "page": 1, "blackPercentile": self.percentiles[0],
                 "whitePercentile": self.percentiles[1]})
        if len(self.recording.channels) > 1:
            self.activate_layer(self.current_channel)

    def activate_layer(self, name):
        if name not in self.planes:
            return
        if name != self.current_channel:
            self.channel_tools[self.current_channel] = self.method.get(), self.percentiles, self.fiji_divisor
            self.draw()  # Capture pending edits before changing the controls.
        self.current_channel = name
        self.channel.set(name)
        self.frame = self.planes[name]
        display, info = self.layer_styles[name]
        self.set_bounds((display["black"], display["white"]), info)
        self.vars["gamma"].set(str(display["gamma"]))
        self.image_color = display["color"]
        preset = next((k for k, v in PRESETS.items() if v == self.image_color), "Custom…")
        self.loading_style = True
        try:
            self.vars["preset"].set(preset)
            method, percentiles, divisor = self.channel_tools[name]
            self.method.set(method)
            self.percentiles = percentiles
            self.fiji_divisor = divisor
            for field, number in zip(self.percentile_inputs, percentiles):
                field.set(f"{number:g}")
            if method == "Percentile":
                self.percentile_panel.grid()
            else:
                self.percentile_panel.grid_remove()
            self.percentile_error.grid_remove()
        finally:
            self.loading_style = False
        self.schedule_draw()

    def navigation(self):
        self.number.set(str(self.page or 1))
        self.slider.set(self.page or 1)
        state = "normal" if self.count > 1 and not self.busy else "disabled"
        for control in (self.slider, self.spin):
            control.configure(state=state)

    def go_to_page(self, page=None):
        if self.busy or not self.count:
            return
        try:
            page = int(self.number.get()) if page is None else page
        except ValueError:
            self.navigation()
            return
        page = min(self.count, max(1, page))
        if page == self.page:
            self.navigation()
            return
        self.busy = True
        self.navigation()
        self.enable_export(False)
        self.status.configure(text=f"Reading page {page}…")
        self.requests.put(page)

    def select_contrast_method(self, event):
        self.fiji_divisor = 0
        if self.method.get() == "Percentile":
            self.percentile_panel.grid()
        else:
            self.percentile_panel.grid_remove()
        self.fit_controls()
        self.auto_contrast()

    def edit_percentiles(self, *_):
        if self.loading_style:
            return
        try:
            lower, upper = (float(value.get()) for value in self.percentile_inputs)
            if not 0 <= lower < upper <= 100:
                raise ValueError
        except ValueError:
            self.percentile_error.configure(text="Use 0–100, with black below white. Showing the last valid settings.")
            if not self.percentile_error.winfo_manager():
                self.percentile_error.grid(row=2, columnspan=2, sticky="w")
                self.fit_controls()
            return
        if self.percentile_error.winfo_manager():
            self.percentile_error.grid_remove()
            self.fit_controls()
        self.percentiles = lower, upper
        if self.method.get() == "Percentile":
            self.auto_contrast()

    def auto_contrast(self):
        if self.frame is None:
            return
        method = self.method.get()
        if method == "Fiji Auto":
            bounds, divisor = fiji_bounds(self.frame, self.fiji_divisor)
            self.set_bounds(bounds, {"method": method, "page": self.page, "divisor": divisor})
            self.fiji_divisor = divisor
            self.status.configure(text=f"Fiji Auto contrast from page {self.page}.")
        else:
            lower, upper = self.percentiles
            bounds = auto_bounds(self.frame, lower, upper)
            self.set_bounds(bounds, {"method": method, "page": self.page,
                                     "blackPercentile": lower, "whitePercentile": upper})
            self.status.configure(text=f"Percentile contrast from page {self.page}.")

    def set_bounds(self, bounds, info):
        low, high = bounds
        padding = (high - low) * 0.2
        start, end = low - padding, high + padding
        for key in ("black", "white"):
            self.display_sliders[key].configure(from_=start if math.isfinite(start) else low,
                                                to=end if math.isfinite(end) else high)
        self.vars["black"].set(str(low))
        self.vars["white"].set(str(high))
        self.auto_info = info

    def schedule_draw(self, *_):
        if self.draw_job is None:
            self.draw_job = self.root.after_idle(self.draw)

    def draw(self):
        self.draw_job = None
        if self.frame is None:
            return
        def number(key, optional=False):
            text = self.vars[key].get().strip()
            if optional and not text:
                return None
            try:
                value = float(text)
            except ValueError:
                value = math.nan
            if not math.isfinite(value):
                raise ValueError(f"Enter a finite number for {key}.")
            return value

        self.settings = self.rendered = self.unannotated = None
        self.enable_export(False)
        try:
            display = {key: number(key) for key in ("black", "white", "gamma")}
            display["color"] = self.image_color
            self.layer_styles[self.current_channel] = display, self.auto_info
            image = None
            layers = []
            displayed = {self.current_channel} if self.editing else self.visible_channels
            for channel, plane in self.planes.items():
                if channel not in displayed:
                    continue
                style, contrast = self.layer_styles[channel]
                layer = render_frame(plane, style)
                image = layer if image is None else ImageChops.add(image, layer)
                path, page = self.refs[channel]
                layers.append({"channel": channel, "file": str(path), "page": page,
                               "display": style, "autoContrast": contrast})
            if image is not None:
                image = mask_missing_pixels(image, [self.planes[layer["channel"]] for layer in layers])
            spacing = number("spacing", optional=True)
            if self.scale_pending and image is not None:
                if spacing is not None and spacing <= 0:
                    raise ValueError("Enter a positive pixel size.")
                defaults = scale_defaults(image, spacing)
                self.scale_pending = False
                self.vars["length"].set(str(defaults["lengthUm"]))
                self.vars["thickness"].set(defaults["thicknessPx"])
                self.vars["size"].set(defaults["labelSizePx"])
                self.vars["weight"].set(defaults["weight"])
                self.vars["position"].set(defaults["position"])
                self.bar_color = defaults["color"]
                self.bar_on.set(defaults["visible"])
            bar = {"visible": self.bar_on.get(), "pixelSizeUm": spacing,
                   "calibration": self.calibration if spacing == self.spacing else "Manual",
                   "lengthUm": number("length"), "position": self.vars["position"].get(),
                   "thicknessPx": int(self.vars["thickness"].get()), "labelSizePx": int(self.vars["size"].get()),
                   "weight": self.vars["weight"].get(), "color": self.bar_color}
            if image is not None and bar["visible"]:
                self.unannotated = image
                image = image.copy()
                draw_scale(image, bar)
        except (ValueError, OverflowError) as error:
            self.preview()
            self.validation.configure(text=str(error))
            return
        self.validation.configure(text="")
        self.rendered = image
        if image is None:
            self.preview()
            return
        primary_layer = layers[0]
        source, local_page = self.refs[primary_layer["channel"]]
        self.settings = {"source": source.name, "sourcePage": local_page, "page": self.page,
                         "display": primary_layer["display"], "autoContrast": primary_layer["autoContrast"], "scaleBar": bar}
        self.settings.update(recording=self.recording.name, layers=layers,
                             missingPixels="transparent where all displayed channels are nonfinite",
                             frameMapping=(str(self.recording.xml) if self.recording.xml
                                           else "Physical page order within numbered chunks"),
                             composition="additive RGB" if len(layers) > 1 else "single")
        self.enable_export(not self.busy)
        self.preview()

    def enable_export(self, enabled):
        for button in self.export_buttons:
            button.configure(state="normal" if enabled else "disabled")

    def capture_preview_position(self):
        self.preview_origin = None
        if self.photo is None or not self.canvas.winfo_viewable():
            return False
        x, y = self.canvas.coords(self.image_item)
        # Keep the displayed position relative to the window as the canvas moves.
        self.preview_origin = (x + self.canvas.winfo_rootx() - self.root.winfo_rootx(),
                               y + self.canvas.winfo_rooty() - self.root.winfo_rooty(),
                               self.photo.width(), self.photo.height())
        self.preview_progress = 0.
        return True

    def advance_preview(self, progress):
        if self.preview_origin is not None:
            self.preview_progress = progress
            if progress >= 1:
                self.preview_origin = None
            self.preview()

    def preview(self):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 2 or height < 2:
            return
        visible = ", ".join(ch for ch in self.planes if ch in self.visible_channels)
        label = f"Overlay  ·  {visible}" if visible else "Overlay"
        if self.editing:
            label = f"Editing {self.current_channel}" if self.current_channel else "Edit channel"
        self.canvas.itemconfigure(self.caption, text=label, width=max(1, width - 18))
        if self.rendered is None:
            self.canvas.itemconfigure(self.image_item, image="")
            self.photo = self.preview_source = None
            self.preview_origin = None
            empty = not self.editing and self.frame is not None and not visible
            self.canvas.coords(self.empty_hint, width / 2, height / 2)
            self.canvas.itemconfigure(self.empty_hint, text="Click an eye icon to show a channel." if empty else "",
                                      width=max(1, width - 20))
            return
        self.canvas.itemconfigure(self.empty_hint, text="")
        scale = min(max(1, width - 6) / self.rendered.width, max(1, height - 36) / self.rendered.height)
        size = max(1, round(self.rendered.width * scale)), max(1, round(self.rendered.height * scale))
        x, y = width / 2, (height + 28) / 2
        if self.preview_origin is not None:
            old_x, old_y, old_width, old_height = self.preview_origin
            old_x -= self.canvas.winfo_rootx() - self.root.winfo_rootx()
            old_y -= self.canvas.winfo_rooty() - self.root.winfo_rooty()
            t = self.preview_progress
            x, y = old_x + (x - old_x) * t, old_y + (y - old_y) * t
            size = round(old_width + (size[0] - old_width) * t), round(old_height + (size[1] - old_height) * t)
        if self.preview_source is not self.rendered or size != (self.photo.width(), self.photo.height()):
            if self.unannotated is not None and size != self.rendered.size:
                preview = self.unannotated.resize(size, Image.Resampling.NEAREST)
                draw_scale(preview, self.settings["scaleBar"], self.rendered.size)
            else:
                preview = self.rendered.resize(size, Image.Resampling.NEAREST)
            photo = ImageTk.PhotoImage(preview)
            self.canvas.itemconfigure(self.image_item, image=photo)
            self.photo = photo
            self.preview_source = self.rendered
        self.canvas.coords(self.image_item, x, y)

    def save(self, suffix):
        if self.draw_job is not None:
            self.root.after_cancel(self.draw_job)
            self.draw()
        if self.busy or self.settings is None:
            return
        stem = self.path.stem if tuple(self.planes) == ("Image",) else (
            f"{self.recording.name}-{'-'.join(layer['channel'] for layer in self.settings['layers'])}")
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=suffix,
            filetypes=[(suffix[1:].upper(), "*" + suffix)],
            initialfile=f"{stem}-page-{self.page}{suffix}")
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != suffix or target.resolve() == self.path.resolve():
            messagebox.showerror("Export", f"Choose an output file ending in {suffix}.", parent=self.root)
            return
        temporary = None
        try:
            with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temporary = Path(handle.name)
                if suffix == ".png":
                    self.rendered.save(handle, format="PNG")
                else:
                    handle.write((json.dumps(self.settings, indent=2, allow_nan=False) + "\n").encode())
            temporary.replace(target)
            self.status.configure(text=f"Saved {target.name}")
        except OSError as error:
            messagebox.showerror("Export", str(error), parent=self.root)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)

    def close(self):
        self.stop_reader()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiff", type=Path, nargs="?", help="Recording folder or individual TIFF to view")
    args = parser.parse_args()
    root = tk.Tk()
    from .workspace import Workspace
    app = Workspace(root)
    if args.tiff:
        if args.tiff.is_dir():
            app.add_folder(args.tiff)
        else:
            app.show_file(args.tiff)
    root.mainloop()


if __name__ == "__main__":
    main()
