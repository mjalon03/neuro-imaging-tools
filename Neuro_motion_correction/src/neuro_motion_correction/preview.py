"""Matched raw and corrected projections for the desktop preview."""

from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageTk
from neuro_processor.catalog import PageCache
from neuro_processor.processing import Summary

from .evaluation import open_comparisons


METHODS = {
    "Mean intensity": "mean",
    "Temporal SD": "sd",
    "Maximum intensity": "max",
    "Local correlation": "localcorr",
}


def project_pair(model, cache, products, stop, progress):
    """Stream matching pages. A pixel must be finite in both movies throughout."""
    summaries = [Summary(model.shape, products) for _ in model.movies]
    last_update = 0
    for n, frame_id in enumerate(model.ids, 1):
        if stop.is_set():
            return None
        planes, valid = model.read(cache, frame_id)
        for summary, plane in zip(summaries, planes):
            summary.add(np.where(valid, plane, np.nan))
        now = monotonic()
        if now - last_update >= 0.2 or n == len(model.ids):
            progress(n, len(model.ids))
            last_update = now
    maps = [dict(summary.maps()) for summary in summaries]
    return {name: (maps[0][name], maps[1][name]) for name in products}


def display_pair(pair, product):
    """Apply a shared linear display range and highlight unscored pixels."""
    valid = np.isfinite(pair[0]) & np.isfinite(pair[1])
    if not valid.any():
        raise ValueError("No pixels with a defined value in both images for this comparison.")
    if product == "localcorr":
        low, high = -1., 1.
    else:
        values = np.concatenate([plane[valid] for plane in pair])
        low, high = np.percentile(values, [1, 99.8])
        if low == high:
            low, high = float(values.min()), float(values.max())
    images = []
    for plane in pair:
        gray = np.full(plane.shape, 128, dtype=np.uint8)
        if high > low:
            gray[valid] = np.rint(255 * np.clip((plane[valid].astype(float) - low) / (high - low), 0, 1))
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        rgb[~valid] = (58, 73, 94)
        images.append(Image.fromarray(rgb))
    return images, low, high


class PreviewWindow(tk.Toplevel):
    def __init__(self, parent, trials):
        super().__init__(parent)
        self.title("Raw and motion-corrected preview")
        self.geometry("900x540")
        self.minsize(560, 320)
        self.trials = list(trials)
        self.stop = Event()
        self.inbox = SimpleQueue()
        self.request = None
        self.maps = {}
        self.images = []
        self.photos = []
        self.frame_info = ""
        self.channel = tk.StringVar(self)
        self.method = tk.StringVar(self, value=next(iter(METHODS)))
        self.status = tk.StringVar(self)
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)
        ttk.Label(top, text="Result").grid(row=0, column=0, sticky="w")
        self.results = ttk.Combobox(top, state="readonly", values=[
            f"{i}. {t.recording} · {t.method_label} · frames {t.span}" for i, t in enumerate(trials, 1)])
        self.results.grid(row=0, column=1, sticky="ew", padx=6)
        self.results.current(0)
        self.results.bind("<<ComboboxSelected>>", self.select_result)
        fields = ttk.Frame(top)
        fields.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(fields, text="Channel").pack(side="left")
        self.channels = ttk.Combobox(fields, textvariable=self.channel, state="readonly", width=12)
        self.channels.pack(side="left", padx=6)
        self.channels.bind("<<ComboboxSelected>>", self.select_method)
        ttk.Label(fields, text="Comparison").pack(side="left")
        method = ttk.Combobox(fields, textvariable=self.method, values=list(METHODS), state="readonly", width=20)
        method.pack(side="left", padx=6)
        method.bind("<<ComboboxSelected>>", self.select_method)
        ttk.Label(self, textvariable=self.status, wraplength=840, padding=6).pack(side="bottom", fill="x")
        panels = ttk.Frame(self)
        panels.pack(fill="both", expand=True)
        panels.rowconfigure(1, weight=1)
        self.canvases = []
        for i, title in enumerate(("Raw", "Motion corrected")):
            panels.columnconfigure(i, weight=1, uniform="image")
            ttk.Label(panels, text=title, anchor="center").grid(row=0, column=i, sticky="ew")
            canvas = tk.Canvas(panels, width=1, height=1, background="#202124", highlightthickness=0)
            canvas.grid(row=1, column=i, sticky="nsew", padx=3, pady=3)
            canvas.bind("<Configure>", self.draw)
            self.canvases.append(canvas)
        self.poll_id = self.after(80, self.poll)
        self.select_result()

    def select_result(self, *_):
        trial = self.trials[self.results.current()]
        self.channels.configure(values=trial.targets)
        if self.channel.get() not in trial.targets:
            self.channel.set(trial.targets[0])
        self.select_method()

    def select_method(self, *_):
        trial = self.trials[self.results.current()]
        channel = self.channel.get()
        product = METHODS[self.method.get()]
        group = "neighbors" if product == "localcorr" else "intensity"
        source = (trial.path, channel)
        if self.request and self.request[:2] != source:
            self.maps.clear()
        if product in self.maps:
            self.stop.set()
            self.request = (*source, group)
            self.show_maps()
            return
        request = (*source, group)
        if self.request == request and not self.stop.is_set():
            return
        self.stop.set()
        self.stop = stop = Event()
        self.request = request
        self.images = []
        self.draw()
        self.status.set("Matching source frames…")
        inbox = self.inbox

        def load():
            cache = PageCache()
            try:
                models = open_comparisons([trial.path], cache, only_channel=channel)
                model = models[channel]
                products = {"localcorr"} if group == "neighbors" else {"mean", "sd", "max"}
                def progress(n, total):
                    inbox.put((stop, "progress", f"Reading matched frames · {n:,} / {total:,}"))
                maps = project_pair(model, cache, products, stop, progress)
                if maps is not None and not stop.is_set():
                    info = f"{len(model.ids):,} matched frames · acquisition {model.ids[0]}–{model.ids[-1]}"
                    inbox.put((stop, "maps", (maps, info)))
            except Exception as exc:
                inbox.put((stop, "error", str(exc)))
            finally:
                cache.close()
        Thread(target=load, daemon=True).start()

    def poll(self):
        try:
            while True:
                stop, kind, payload = self.inbox.get_nowait()
                if stop.is_set():
                    continue
                if kind == "maps":
                    maps, self.frame_info = payload
                    self.maps.update(maps)
                    self.show_maps()
                elif kind == "error":
                    self.stop.set()
                    self.status.set(f"Could not preview this result · {payload}")
                else:
                    self.status.set(payload)
        except Empty:
            pass
        self.poll_id = self.after(80, self.poll)

    def show_maps(self):
        product = METHODS[self.method.get()]
        try:
            self.images, low, high = display_pair(self.maps[product], product)
            self.status.set(f"{self.frame_info} · shared display {low:.4g} to {high:.4g} · blue-gray = excluded")
        except ValueError as exc:
            self.images = []
            self.status.set(f"{self.frame_info} · {exc}")
        self.draw()

    def draw(self, *_):
        self.photos = []
        for i, canvas in enumerate(self.canvases):
            canvas.delete("all")
            if self.images:
                width, height = canvas.winfo_width(), canvas.winfo_height()
                img = self.images[i]
                factor = min(width / img.width, height / img.height)
                size = (max(1, round(img.width * factor)), max(1, round(img.height * factor)))
                photo = ImageTk.PhotoImage(img.resize(size, Image.Resampling.NEAREST), master=self)
                self.photos.append(photo)
                canvas.create_image(width / 2, height / 2, image=photo)

    def destroy(self):
        self.stop.set()
        self.after_cancel(self.poll_id)
        super().destroy()
        # Release Tk-owned objects on the UI thread when a preview closes.
        self.photos.clear()
        self.images.clear()
        self.maps.clear()
        self.channel = self.method = self.status = None
