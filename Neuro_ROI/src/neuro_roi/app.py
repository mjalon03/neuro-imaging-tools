"""Neuro ROI desktop workspace."""

import os
from pathlib import Path
import platform
import subprocess
import threading
from queue import Queue, Empty
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk
from neuro_imaging_tools.workspace import configure_styles, RAIL
from .library import load_recordings
from neuro_processor.picker import choose_recording_paths
from neuro_processor.processing import Summary, frame_reader
from .core import METHODS, identity, process
from .review import Result, write_trace


class Workspace:
    def __init__(self, root):
        self.root = root
        configure_styles(root)
        root.title("Neuro ROI")
        root.geometry("1220x760")
        root.minsize(850, 560)
        self.tracks = []
        self.track = None
        self.result = self.compare = self.plane = self.photo = self.trace_values = None
        self.queue = Queue()
        self.busy = False
        self.displayed_frame = None
        self.vars = {}
        self.destination = None
        self.status = tk.StringVar(value="Add a recording or open a saved ROI set.")
        self.modality = tk.StringVar(value="Neuronal calcium")
        self.method = tk.StringVar(value=METHODS[self.modality.get()][0])
        split = tk.PanedWindow(root, orient="horizontal", sashwidth=4, bg="#b2b2b2", borderwidth=0)
        split.pack(fill="both", expand=True)
        self.split = split
        rail = ttk.Frame(split, style="Rail.TFrame", padding=10)
        split.add(rail, width=236, minsize=150)
        ttk.Label(rail, text="Library", font="TkHeadingFont", style="Rail.TLabel").pack(anchor="w")
        ttk.Button(rail, text="+  Add recordings…", style="Rail.TButton", command=self.add).pack(
            fill="x", pady=6
        )
        self.library = tk.Listbox(
            rail,
            bg=RAIL,
            fg="#242424",
            selectbackground="#b8b8b8",
            selectforeground="#242424",
            exportselection=False,
            highlightthickness=0,
            borderwidth=0,
        )
        self.library.pack(fill="both", expand=True)
        self.library.bind("<<ListboxSelect>>", self.select_track)
        ttk.Button(rail, text="Open saved result…", command=self.load).pack(fill="x")

        self.rail = rail
        center = ttk.Frame(split, padding=8)
        split.add(center, stretch="always", minsize=290)
        header = ttk.Frame(center)
        header.pack(fill="x")
        ttk.Button(header, text="Library", command=self.toggle_library).pack(side="left")
        self.mode = tk.StringVar(value="Edit")
        for value in ("View", "Edit"):
            ttk.Radiobutton(
                header,
                text=value,
                value=value,
                variable=self.mode,
                style="Mode.Toolbutton",
                command=self.layout,
            ).pack(side="left")
        self.title = ttk.Label(header, text="Recording", font="TkHeadingFont")
        self.title.pack(side="left", padx=6)
        ttk.Button(header, text="Compare sets…", command=self.compare_set).pack(side="right")
        self.canvas = tk.Canvas(center, bg="#242424", highlightthickness=0, width=200, height=200)
        self.canvas.pack(fill="both", expand=True, pady=6)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.pick_roi)
        nav = ttk.Frame(center)
        nav.pack(fill="x")
        ttk.Label(nav, text="Frame").pack(side="left")
        self.frame = tk.StringVar(value="1")
        self.spin = ttk.Spinbox(
            nav, from_=1, to=1, width=7, textvariable=self.frame, command=self.show_frame
        )
        self.spin.pack(side="left")
        self.spin.bind("<Return>", lambda e: self.show_frame())
        ttk.Button(nav, text="Show frame", command=self.show_frame).pack(side="left")
        self.projection = tk.StringVar(value="Mean")
        ttk.Combobox(
            nav,
            state="readonly",
            values=("Mean", "SD", "Maximum", "Local correlation"),
            textvariable=self.projection,
            width=14,
        ).pack(side="left", padx=(6, 0))
        ttk.Button(nav, text="Show", command=self.show_projection).pack(side="left")
        self.trace_canvas = tk.Canvas(center, height=90, bg="#ededed", highlightthickness=0)
        self.trace_canvas.pack(fill="x", pady=6)
        self.trace_canvas.bind("<Configure>", lambda e: self.draw_trace())
        self.trace_canvas.bind("<Button-1>", self.jump_trace)
        self.progressbar = ttk.Progressbar(center, mode="indeterminate")
        ttk.Label(center, textvariable=self.status, wraplength=540).pack(anchor="w")
        inspector = ttk.Frame(split, padding=10)
        split.add(inspector, width=310, minsize=275)
        self.inspector = inspector
        self.tabs = ttk.Notebook(inspector)
        self.tabs.pack(fill="both", expand=True)
        setup, review = ttk.Frame(self.tabs, padding=8), ttk.Frame(self.tabs, padding=8)
        self.tabs.add(setup, text="Detect")
        self.tabs.add(review, text="Review")
        self.mode_box = self.choice(setup, "Imaging type", self.modality, tuple(METHODS))
        self.method_box = self.choice(setup, "Method", self.method, METHODS[self.modality.get()])
        self.mode_box.bind("<<ComboboxSelected>>", self.change_mode)
        self.method_box.bind("<<ComboboxSelected>>", lambda e: self.fields())
        self.form = ttk.Frame(setup)
        self.form.pack(fill="x")
        self.action = ttk.Button(setup, text="Run method…", command=self.run)
        self.action.pack(fill="x", pady=6)
        self.names = tk.Listbox(review, selectmode="extended", exportselection=False, height=12)
        self.names.pack(fill="both", expand=True)
        self.names.bind("<<ListboxSelect>>", self.highlight)
        for label, cmd in [
            ("Accept", lambda: self.flag("Accepted")),
            ("Reject", lambda: self.flag("Rejected")),
            ("Mark uncertain", lambda: self.flag("Uncertain")),
            ("Show raw fluorescence trace", self.trace),
            ("Save trace CSV…", self.export_trace),
            ("Open result folder", self.open_folder),
        ]:
            ttk.Button(review, text=label, command=cmd).pack(fill="x", pady=1)
        self.fields()
        root.report_callback_exception = lambda typ, err, tb: messagebox.showerror(
            "Neuro ROI", str(err), parent=root
        )
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(75, self.poll)

    def choice(self, parent, label, var, values):
        ttk.Label(parent, text=label).pack(anchor="w", pady=(6, 0))
        c = ttk.Combobox(parent, state="readonly", values=values, textvariable=var)
        c.pack(fill="x")
        return c

    def change_mode(self, _=None):
        choices = METHODS[self.modality.get()]
        self.method_box.configure(values=choices)
        self.method.set(choices[0])
        self.fields()

    def fields(self):
        for w in self.form.winfo_children():
            w.destroy()
        tr = self.track
        method = self.method.get()
        params = [("first", "First frame", 1), ("last", "Last frame", len(tr.frames) if tr else 1)]
        if method in ("CaImAn CNMF", "Suite2p", "VolPy Mask R-CNN"):
            params.append(("fps", "Sampling rate (Hz)", round(tr.fps, 6) if tr and tr.fps else ""))
        self.vars = {}
        for row, (key, title, value) in enumerate(params):
            ttk.Label(self.form, text=title).grid(row=row, column=0, sticky="w", pady=4)
            var = self.vars[key] = tk.StringVar(value="" if value is None else value)
            ttk.Entry(self.form, textvariable=var, width=10).grid(row=row, column=1, padx=4)

    def work(self, title, function, done):
        if self.busy:
            raise ValueError("A task is already running.")
        self.status.set(title)
        self.busy = True
        self.progressbar.pack(fill="x", pady=2)
        self.progressbar.start(12)

        def worker():
            try:
                self.queue.put(("done", done, function()))
            except Exception as err:
                self.queue.put(("error", None, str(err)))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, cb, value = self.queue.get_nowait()
                if kind == "status":
                    self.status.set(value)
                else:
                    self.busy = False
                    self.progressbar.stop()
                    self.progressbar.pack_forget()
                    if kind == "done":
                        cb(value)
                    else:
                        self.status.set("Task stopped.")
                        messagebox.showerror("Neuro ROI", value, parent=self.root)
        except Empty:
            pass
        finally:
            self.root.after(75, self.poll)

    def progress(self, s):
        self.queue.put(("status", None, s))

    def ready(self):
        if self.busy:
            raise ValueError("Wait for the current task to finish.")

    def add(self):
        self.ready()
        paths = choose_recording_paths(self.root, Path.home())
        if not paths:
            return

        def update(answer):
            (tracks, errors), _ = answer
            for t in tracks:
                incoming = {f.path for f in t.frames}
                for i in reversed(range(len(self.tracks))):
                    old = self.tracks[i]
                    if old.channel == t.channel and {f.path for f in old.frames} < incoming:
                        self.tracks.pop(i)
                        self.library.delete(i)
                        if self.track is old:
                            self.track = None
                if not any(identity(t) == identity(other) for other in self.tracks):
                    self.tracks.append(t)
                    self.library.insert("end", f"{t.channel}  ·  {t.name}")
            if tracks and self.track is None:
                self.library.selection_set(0)
                self.select_track()
            self.status.set(f"{len(self.tracks)} channel recordings.")
            if errors:
                messagebox.showwarning("Import", "\n".join(errors[:10]), parent=self.root)

        self.work(
            "Indexing recordings…", lambda: load_recordings(paths, self.progress, self.tracks), update
        )

    def select_track(self, _=None):
        if self.busy or not self.library.curselection():
            return
        self.track = self.tracks[self.library.curselection()[0]]
        self.result = self.compare = self.trace_values = None
        self.names.delete(0, "end")
        self.frame.set("1")
        self.spin.configure(to=len(self.track.frames))
        self.fields()
        self.title.configure(text=f"{self.track.name}  ·  {self.track.channel}")
        self.show_frame()
        self.draw_trace()

    def show_frame(self):
        if self.busy or not self.track:
            return
        n = int(self.frame.get())
        if not 1 <= n <= len(self.track.frames):
            raise ValueError("Frame is outside the recording.")
        self.track.check_sources()
        with frame_reader(self.track, None) as read:
            self.plane = read(self.track.frames[n - 1])
        self.displayed_frame = n
        self.draw()

    def layout(self):
        if self.mode.get() == "View":
            self.split.forget(self.inspector)
        elif str(self.inspector) not in map(str, self.split.panes()):
            self.split.add(self.inspector, width=310, minsize=275)

    def toggle_library(self):
        if str(self.rail) in map(str, self.split.panes()):
            self.split.forget(self.rail)
        else:
            self.split.add(self.rail, before=self.split.panes()[0], width=236, minsize=150)

    def highlight(self, _=None):
        self.trace_values = None
        if self.result and self.result.events and self.names.curselection():
            event = self.result.events[self.names.curselection()[0]]
            self.frame.set(self.result.job["first"] - 1 + int(event["roa_start_frame"]))
            if self.track:
                self.show_frame()
        self.draw_trace()
        self.draw()

    def show_projection(self):
        self.ready()
        self.displayed_frame = None
        key = {"Mean": "mean", "SD": "sd", "Maximum": "max", "Local correlation": "localcorr"}[
            self.projection.get()
        ]
        if key == "mean" and self.result:
            self.plane = self.result.mean
            self.draw()
            return
        track = self.track
        if track is None:
            raise ValueError("Add the original recording to compute this projection.")
        first, last = (
            (self.result.job["first"], self.result.job["last"])
            if self.result
            else (int(self.vars["first"].get()), int(self.vars["last"].get()))
        )
        if not 1 <= first <= last <= len(track.frames) or (key == "localcorr" and first == last):
            raise ValueError("Choose a valid frame interval. Correlation requires at least two frames.")

        def compute():
            track.check_sources()
            summary = Summary(track.shape, {key})
            with frame_reader(track, None) as read:
                for i, f in enumerate(track.frames[first - 1 : last]):
                    summary.add(read(f))
                    if i % 200 == 0:
                        self.progress(f"Computing projection · frame {first + i}")
            return dict(summary.maps())[key]

        def finished(plane):
            self.plane = plane
            self.draw()
            self.status.set(f"{self.projection.get()} · frames {first}–{last}")

        self.work("Computing projection…", compute, finished)

    def run(self):
        self.ready()
        if not self.track:
            raise ValueError("Select a channel recording first.")
        m = self.method.get()
        p = dict(method=m, modality=self.modality.get())
        for key, v in self.vars.items():
            p[key] = (float if key == "fps" else int)(v.get())
        dest = filedialog.askdirectory(
            title="Save this run in…", initialdir=self.destination or self.track.folder
        )
        if not dest:
            return
        self.destination = dest
        track = self.track

        self.work(
            "Preparing selected frames…",
            lambda: process(track, dest, p, self.progress),
            lambda path: self.display(Result(path)),
        )

    def load(self):
        self.ready()
        path = filedialog.askdirectory(title="Open ROI run folder")
        if path:
            self.display(Result(path))

    def display(self, result):
        self.result = result
        self.compare = self.trace_values = None
        match = next((i for i, t in enumerate(self.tracks) if identity(t) == result.job["source"]), None)
        self.library.selection_clear(0, "end")
        self.track = None if match is None else self.tracks[match]
        if match is not None:
            self.library.selection_set(match)
            self.spin.configure(to=len(self.track.frames))
        self.displayed_frame = None
        self.plane = result.mean
        self.title.configure(text=result.folder.name.split("_roi_")[0])
        self.refresh_names()
        self.draw()
        self.draw_trace()
        self.mode.set("Edit")
        self.layout()
        self.tabs.select(1)
        self.status.set(
            "Begonia · select an event to inspect its onset. On a movie frame, green marks activity at that frame."
            if result.activity is not None
            else f"{result.job['method']} · {len(result.names)} regions · select a region to inspect it."
        )
        self.fields()

    def compare_set(self):
        self.ready()
        if not self.result:
            raise ValueError("Open the first result before comparing.")
        if self.compare:
            self.compare = None
            self.status.set(self.result.job["method"])
        else:
            path = filedialog.askdirectory(title="Select the second result")
            if not path:
                return
            other = Result(path)
            if any(self.result.job[k] != other.job[k] for k in ("source", "first", "last")):
                raise ValueError("For comparison select the same recording and frame interval.")
            a, b = self.result.crop, other.crop
            if max(a[0], b[0]) >= min(a[1], b[1]) or max(a[2], b[2]) >= min(a[3], b[3]):
                raise ValueError("The two analyzed fields do not overlap.")
            self.compare = other
            self.status.set(
                f"Green: {self.result.job['method']} · magenta: {other.job['method']} · white: matching boundary (common field)"
            )
        self.draw()

    def refresh_names(self):
        self.names.delete(0, "end")
        if self.result.activity is not None:
            base = self.result.job["first"] - 1
            for i, event in enumerate(self.result.events):
                first = base + int(event["roa_start_frame"])
                last = base + int(event["roa_end_frame"]) - 1
                self.names.insert("end", f"Event {i + 1}  ·  frames {first}–{last}")
        for i, name in enumerate(self.result.names):
            flag = self.result.flags.get(str(i))
            self.names.insert("end", f"{name}   ·   {flag}" if flag else name)

    def flag(self, status):
        if self.result and self.result.matrix is not None and self.names.curselection():
            self.result.set_status(self.names.curselection(), status)
            self.trace_values = None
            self.refresh_names()
            self.draw()
            self.draw_trace()

    def draw(self):
        if self.plane is None:
            return
        a = self.plane
        valid = np.isfinite(a)
        pixels = np.zeros(a.shape, np.uint8)
        if valid.any():
            lo, hi = np.percentile(a[valid], [1, 99.8])
            if hi > lo:
                pixels[valid] = np.clip((a[valid] - lo) / (hi - lo) * 255, 0, 255).astype("uint8")
        rgb = np.repeat(pixels[:, :, None], 3, axis=2)
        rgb[~valid] = (75, 85, 94)
        if self.result:
            selected = self.names.curselection()
            edge = self.result.boundaries(
                selected[0] if len(selected) == 1 and not self.compare else None, self.displayed_frame
            )
            rgb[edge] = (102, 235, 148)
            if self.compare:
                other_edge = self.compare.boundaries(frame=self.displayed_frame)
                rgb[other_edge] = (237, 111, 222)
                rgb[other_edge & edge] = 255
                a, b = self.result.crop, self.compare.crop
                common = np.zeros(pixels.shape, bool)
                common[max(a[0], b[0]) : min(a[1], b[1]), max(a[2], b[2]) : min(a[3], b[3])] = True
                rgb[~common] = (64, 71, 78)
        im = Image.fromarray(rgb)
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        scale = min(cw / im.width, ch / im.height)
        im = im.resize(
            (max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.NEAREST
        )
        self.display_size = (cw, ch, im.width, im.height)
        self.photo = ImageTk.PhotoImage(im)
        self.canvas.delete("all")
        self.canvas.create_image(cw / 2, ch / 2, image=self.photo)

    def pick_roi(self, event):
        if self.busy or not self.result or self.result.matrix is None or self.compare:
            return
        cw, ch, w, h = self.display_size
        y = int(np.floor((event.y - (ch - h) / 2) * self.plane.shape[0] / h))
        x = int(np.floor((event.x - (cw - w) / 2) * self.plane.shape[1] / w))
        y0, y1, x0, x1 = self.result.crop
        if not (y0 <= y < y1 and x0 <= x < x1):
            return
        col = (y - y0) * (x1 - x0) + x - x0
        hits = self.result.matrix[:, col].nonzero()[0].tolist()
        if not hits:
            return
        current = self.names.curselection()
        idx = (
            hits[(hits.index(current[0]) + 1) % len(hits)] if current and current[0] in hits else hits[0]
        )
        self.names.selection_clear(0, "end")
        self.names.selection_set(idx)
        self.names.see(idx)
        self.highlight()

    def jump_trace(self, event):
        if not self.trace_values or self.busy:
            return
        result, idx, frames, values = self.trace_values
        fraction = np.clip((event.x - 5) / max(1, self.trace_canvas.winfo_width() - 10), 0, 1)
        self.frame.set(result.job["first"] + round(fraction * (len(frames) - 1)))
        self.show_frame()

    def trace(self):
        self.ready()
        sel = self.names.curselection()
        if self.result and self.result.activity is not None:
            raise ValueError(
                "Select an event to jump to its onset. The backend activity traces are in activity_traces.mat."
            )
        if not self.result or len(sel) != 1:
            raise ValueError("Select one region and load its recording to view its trace.")
        idx = sel[0]
        result, track = self.result, self.track
        if not track:
            raise ValueError("Add the original recording, then reopen this saved result.")

        def done(data):
            self.trace_values = (result, idx, *data)
            self.draw_trace()
            self.status.set(f"{result.names[idx]} · weighted raw fluorescence")

        self.work("Reading original fluorescence…", lambda: result.trace(track, idx), done)

    def draw_trace(self):
        c = self.trace_canvas
        c.delete("all")
        if self.trace_values is None:
            c.create_text(10, 15, text="ROI trace", anchor="w")
            return
        result, idx, frames, data = self.trace_values
        c.create_text(8, 10, text=result.names[idx] + " · raw fluorescence", anchor="w")
        a = data[:, 0]
        lo, hi = (np.nanmin(a), np.nanmax(a)) if np.isfinite(a).any() else (0, 1)
        previous = None
        for i, v in enumerate(a):
            if not np.isfinite(v):
                previous = None
                continue
            point = (
                5 + i * (c.winfo_width() - 10) / max(1, len(a) - 1),
                80 - (v - lo) * 56 / (hi - lo or 1),
            )
            if previous:
                c.create_line(*previous, *point, fill="#286547")
            else:
                c.create_oval(point[0] - 1, point[1] - 1, point[0] + 1, point[1] + 1, fill="#286547")
            previous = point

    def export_trace(self):
        if not self.trace_values:
            raise ValueError("Calculate the trace first.")
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="roi_trace.csv")
        if path:
            write_trace(path, *self.trace_values)

    def open_folder(self):
        if not self.result:
            return
        folder = str(self.result.folder)
        if platform.system() == "Windows":
            os.startfile(folder)
        else:
            subprocess.Popen(["open" if platform.system() == "Darwin" else "xdg-open", folder])

    def close(self):
        if self.busy:
            messagebox.showinfo(
                "Neuro ROI",
                "An operation is running. Wait for the detector to finish before closing.",
            )
        else:
            self.root.destroy()


def main():
    root = tk.Tk()
    Workspace(root)
    root.mainloop()


if __name__ == "__main__":
    main()
