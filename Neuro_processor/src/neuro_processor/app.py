"""Neuro_processor desktop app."""

import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .catalog import PageCache, discover_inputs, generic_track
from .picker import choose_recording_paths
from .processing import PRODUCTS, image_bytes, plan, run


def size(value):
    return f"{value / 2**30:.2f} GiB" if value >= 2**30 else f"{value / 2**20:.1f} MiB"


class Cancelled(Exception):
    pass


class App:
    def __init__(self, root):
        self.root = root
        root.title("Neuro Processor")
        root.geometry("1080x740")
        root.minsize(840, 620)
        self.tracks = {}
        self.row_ids = {}
        self.files = PageCache()
        self.errors = []
        self.events = SimpleQueue()
        self.stop = threading.Event()
        self.busy = False
        self.closing = False
        self.last_run = None
        self.import_location = Path.cwd()
        self.output = tk.StringVar()
        self.stage = tk.StringVar(value="auto")
        self.start = tk.StringVar(value="1")
        self.end = tk.StringVar()
        self.status = tk.StringVar(value="Add recording folders or TIFF files to begin.")
        self.detail = tk.StringVar()
        self.estimate = tk.StringVar()
        self.products = {key: tk.BooleanVar(value=key in ("mean", "sd")) for key in PRODUCTS}
        page = ttk.Frame(root, padding=16)
        page.pack(fill="both", expand=True)
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)

        bar = ttk.Frame(page)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(bar, text="Recordings", font=("TkDefaultFont", 16, "bold")).pack(side="left")
        self.buttons = []
        self.action(bar, "Add recordings…", self.choose_recordings)
        self.action(bar, "Manual file order…", self.manual)
        self.action(bar, "Scan issues…", self.issues)
        self.action(bar, "Select all", self.select_all)
        table = ttk.Frame(page)
        table.grid(row=1, column=0, sticky="nsew")
        table.rowconfigure(0, weight=1)
        table.columnconfigure(0, weight=1)
        columns = ("recording", "channel", "chunks", "frames", "shape", "rate", "spacing")
        self.tree = ttk.Treeview(table, columns=columns, show="headings", selectmode="extended", height=8)
        for key, label, width in zip(columns, ("Recording", "Channel", "Chunks", "Frames", "Width × height", "Hz", "µm/px (X, Y)"),
                                     (265, 65, 55, 82, 105, 65, 130)):
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, minwidth=50, stretch=key=="recording")
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(table, command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self.update)
        ttk.Label(page, textvariable=self.detail, wraplength=900).grid(row=2, column=0, sticky="w", pady=5)
        self.action(page, "Inspect selected channel…", self.inspect, pack=False).grid(row=3, column=0, sticky="w")

        options = ttk.LabelFrame(page, text="Export", padding=10)
        options.grid(row=4, column=0, sticky="ew", pady=10)
        options.columnconfigure(1, weight=1)
        choices = ttk.Frame(options)
        choices.grid(row=0, column=0, columnspan=3, sticky="w")
        for key, label in zip(PRODUCTS, ("Mean", "Temporal SD", "Temporal max", "Local correlation", "Continuous movie")):
            button = ttk.Checkbutton(choices, text=label, variable=self.products[key], command=self.update)
            button.pack(side="left", padx=(0, 10))
            if key == "movie":
                self.movie_button = button
        rangebar = ttk.Frame(options)
        rangebar.grid(row=1, column=0, columnspan=3, sticky="w", pady=9)
        for label, var in (("First frame", self.start), ("Last frame (blank = last)", self.end)):
            ttk.Label(rangebar, text=label).pack(side="left")
            ttk.Entry(rangebar, textvariable=var, width=8).pack(side="left", padx=(5, 14))
            var.trace_add("write", self.update)
        ttk.Label(rangebar, text="Source stage fallback").pack(side="left")
        ttk.Combobox(rangebar, textvariable=self.stage, values=("auto", "raw", "registered", "unknown"),
                     state="readonly", width=12).pack(side="left", padx=5)
        ttk.Label(options, text="Output folder").grid(row=2, column=0, sticky="w")
        ttk.Entry(options, textvariable=self.output).grid(row=2, column=1, sticky="ew", padx=6)
        self.action(options, "Choose…", self.choose_output, pack=False).grid(row=2, column=2)
        ttk.Label(options, textvariable=self.estimate).grid(row=3, column=0, columnspan=3, sticky="w", pady=(7, 0))
        actions = ttk.Frame(page)
        actions.grid(row=5, column=0, sticky="w")
        self.export_btn = self.action(actions, "Process selected", self.process)
        self.cancel_btn = ttk.Button(actions, text="Cancel", command=self.stop.set, state="disabled")
        self.cancel_btn.pack(side="left", padx=4)
        self.open_btn = self.action(actions, "Open results in Neuro_visualizer", self.open_results)
        self.progress = ttk.Progressbar(page)
        self.progress.grid(row=6, column=0, sticky="ew", pady=(10, 5))
        ttk.Label(page, textvariable=self.status, wraplength=940).grid(row=7, column=0, sticky="w")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.update()
        root.after(100, self.poll)

    def action(self, parent, label, callback, pack=True):
        button = ttk.Button(parent, text=label, command=callback)
        if pack:
            button.pack(side="left", padx=4)
        self.buttons.append(button)
        return button

    def select_all(self):
        self.tree.selection_set(self.tree.get_children())

    def selected(self):
        return [self.tracks[key] for key in self.tree.selection()]

    def options(self):
        selected = [k for k, v in self.products.items() if v.get()]
        start = int(self.start.get() or 1)
        end = int(self.end.get()) if self.end.get().strip() else None
        return plan(self.selected(), start, end, selected), selected

    def update(self, *_):
        selected = self.selected()
        can_merge = any(track.chunk_count > 1 for track in selected)
        self.movie_button.state(["!disabled" if can_merge else "disabled"])
        if not can_merge:
            self.products["movie"].set(False)
        self.detail.set(f"{len(selected)} channel(s) selected" +
                        (f"   ·   {selected[0].folder}" if len(selected)==1 else ""))
        try:
            jobs, products = self.options()
            count = sum(image_bytes(j, products) for j in jobs)
            self.estimate.set(f"Estimated image data   {size(count)}   ·   metadata and TIFF headers additional")
            enabled = True
        except ValueError as exc:
            self.estimate.set(str(exc) if selected else "Select one or more channel rows.")
            enabled = False
        self.export_btn.configure(state="normal" if enabled and not self.busy else "disabled")
        self.open_btn.configure(state="normal" if self.last_run and not self.busy else "disabled")

    def choose_recordings(self):
        initial = self.import_location if self.import_location.is_dir() else Path.home()
        paths = choose_recording_paths(self.root, initial)
        if paths:
            self.import_location = paths[0].parent
            self.scan_inputs(paths)

    def choose_output(self):
        path = filedialog.askdirectory(parent=self.root)
        if path:
            self.output.set(path)
        return path

    def cancelled(self):
        if self.stop.is_set():
            raise Cancelled()

    def start_worker(self, work, message, *, scanning=False):
        self.busy = True
        self.stop.clear()
        self.status.set(message)
        for b in self.buttons:
            b.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.progress.configure(mode="indeterminate" if scanning else "determinate", value=0, maximum=100)
        if scanning:
            self.progress.start(40)
        def wrapper():
            try:
                result = work()
                self.events.put(("result", result))
            except Cancelled:
                self.events.put(("cancel", None))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=wrapper, daemon=True).start()

    def scan_status(self, message):
        self.cancelled()
        self.events.put(("status", message))

    def scan_inputs(self, paths):
        previous = tuple(self.tracks.values())
        def scan():
            result, roots = discover_inputs(paths, self.scan_status, self.files, previous)
            return "scan", result, roots
        self.start_worker(scan, f"Scanning {len(paths)} selected item(s)…", scanning=True)

    def register(self, tracks):
        ids = []
        for track in tracks:
            key = (track.folder, track.name, track.channel)
            rate = track.fps
            values = (track.name, track.channel, track.chunk_count, f"{len(track.frames):,}",
                      f"{track.shape[1]} × {track.shape[0]}", f"{rate:.3f}" if rate else "—",
                      ", ".join("—" if x is None else f"{x:.4g}" for x in track.spacing))
            if key in self.row_ids:
                iid = self.row_ids[key]
                self.tree.item(iid, values=values)
            else:
                iid = self.tree.insert("", "end", values=values)
                self.row_ids[key] = iid
            self.tracks[iid] = track
            ids.append(iid)
        if ids:
            self.tree.selection_set(ids)
            self.tree.see(ids[0])

    def poll(self):
        try:
            while True:
                event, data = self.events.get_nowait()
                if event == "status":
                    self.status.set(data)
                    continue
                if event == "progress":
                    done, total, text = data
                    self.status.set(text)
                    self.progress.configure(maximum=total, value=done)
                    continue
                self.busy = False
                if str(self.progress.cget("mode")) == "indeterminate":
                    self.progress.stop()
                    self.progress.configure(mode="determinate", value=0)
                if self.closing:
                    self.files.close()
                    self.root.destroy()
                    return
                for button in self.buttons:
                    button.configure(state="normal")
                self.cancel_btn.configure(state="disabled")
                if event == "error":
                    self.status.set("Processing stopped.")
                    messagebox.showerror("Neuro Processor", data, parent=self.root)
                elif event == "cancel":
                    self.status.set("Cancelled.")
                elif data[0] == "scan":
                    tracks, errors = data[1]
                    if len(data) == 3:
                        for key, iid in list(self.row_ids.items()):
                            if any(key[0].is_relative_to(folder) for folder in data[2]):
                                self.tree.delete(iid)
                                del self.tracks[iid]
                                del self.row_ids[key]
                    self.register(tracks)
                    self.errors = errors + [f"{t.name} {t.channel}: {w}" for t in tracks for w in t.warnings]
                    self.status.set(f"Loaded {len(tracks)} channel(s). Scan issues: {len(self.errors)}.")
                else:
                    self.last_run = data[1]
                    self.status.set(f"Saved {self.last_run}")
                self.update()
        except Empty:
            pass
        self.root.after(100, self.poll)

    def show_text(self, title, content):
        window = tk.Toplevel(self.root)
        window.title(title)
        area = tk.Text(window, width=92, height=20, wrap="word", padx=10, pady=8)
        bar = ttk.Scrollbar(window, command=area.yview)
        bar.pack(side="right", fill="y")
        area.configure(yscrollcommand=bar.set)
        area.pack(fill="both", expand=True)
        area.insert("end", content)
        area.configure(state="disabled")

    def inspect(self):
        selected = self.selected()
        if not selected:
            return
        blocks = []
        for track in selected:
            ranges = []
            for frame in track.frames:
                if ranges and ranges[-1][0] == frame.path and ranges[-1][2]+1 == frame.page:
                    ranges[-1][2] = frame.page
                else:
                    ranges.append([frame.path, frame.page, frame.page])
            blocks.append("\n".join([f"{track.name} · {track.channel} · {track.dtype}", track.order_source,
                        *[f"{p.name}    pages {a:,}–{b:,}" for p, a, b in ranges], *track.warnings]))
        self.show_text("Channel details", "\n\n".join(blocks))

    def issues(self):
        self.show_text("Latest scan issues", "\n".join(self.errors) or "No issues recorded.")

    def manual(self):
        names = filedialog.askopenfilenames(parent=self.root, title="Choose chunks for one channel",
                                             filetypes=[("TIFF", "*.tif *.tiff *.btf *.tf8"), ("All files", "*")])
        if not names:
            return
        paths = list(map(Path, names))
        window = tk.Toplevel(self.root)
        window.title("Manual channel order")
        window.transient(self.root)
        window.grab_set()
        ttk.Label(window, text="Order the chunks from earliest to latest. Each page represents one time point.").pack(padx=10, pady=6)
        listing = tk.Listbox(window, width=85, height=10)
        listing.pack(fill="both", expand=True, padx=10)
        for path in paths:
            listing.insert("end", str(path))
        bar = ttk.Frame(window)
        bar.pack(padx=8, pady=7)
        def move(offset):
            selection = listing.curselection()
            if selection:
                i = selection[0]
                j = i + offset
                if 0 <= j < len(paths):
                    path = paths.pop(i)
                    paths.insert(j, path)
                    listing.delete(i)
                    listing.insert(j, str(path))
                    listing.selection_set(j)
        for label, offset in (("Move up", -1), ("Move down", 1)):
            ttk.Button(bar, text=label, command=lambda d=offset: move(d)).pack(side="left")
        name = tk.StringVar(value=paths[0].parent.name)
        channel = tk.StringVar(value="1")
        for label, var in (("Recording", name), ("Channel number", channel)):
            ttk.Label(bar, text=label).pack(side="left", padx=4)
            ttk.Entry(bar, textvariable=var, width=14).pack(side="left")
        def accept():
            title = name.get().strip()
            if not title or not channel.get().isdigit() or int(channel.get()) < 1:
                messagebox.showerror("Manual order", "Enter a recording name and a positive channel number.", parent=window)
                return
            ch = f"Ch{int(channel.get())}"
            window.destroy()
            self.start_worker(lambda: ("scan", ([generic_track(title, ch, paths, manual=True, cache=self.files)], [])),
                              "Inspecting ordered chunks…", scanning=True)
        ttk.Button(bar, text="Use order", command=accept).pack(side="left", padx=5)

    def process(self):
        try:
            jobs, products = self.options()
            if not self.output.get().strip() and not self.choose_output():
                return
            output, stage = Path(self.output.get()).expanduser(), self.stage.get()
            def report(done, total, text):
                self.events.put(("progress", (done, total, text)))
            self.start_worker(lambda: ("run", run(jobs, products, output, stage, report, self.cancelled, self.files)), "Starting export…")
        except (ValueError, OSError) as exc:
            messagebox.showerror("Process selected", str(exc), parent=self.root)

    def open_results(self):
        exe = "neuro-view.exe" if sys.platform == "win32" else "neuro-view"
        bindir = "Scripts" if sys.platform == "win32" else "bin"
        candidates = [Path(sys.executable).parent / exe]
        # Support independently installed sibling virtual environments in a checkout.
        for root in (Path(sys.prefix).parent, *Path(__file__).resolve().parents):
            if root.name == "Neuro_processor":
                candidates.append(root.parent / "Neuro_visualizer" / ".venv" / bindir / exe)
        path = next((str(p) for p in candidates if p.is_file()), shutil.which(exe))
        if not path:
            path = filedialog.askopenfilename(parent=self.root, title="Locate the installed neuro-view executable")
        if path:
            try:
                subprocess.Popen([path, str(self.last_run)])
            except OSError as exc:
                messagebox.showerror("Open viewer", str(exc), parent=self.root)

    def close(self):
        if self.busy:
            self.closing = True
            self.stop.set()
            self.status.set("Closing after the current operation stops…")
        else:
            self.files.close()
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, help="Recording or parent folder to scan on launch")
    args = parser.parse_args()
    root = tk.Tk()
    app = App(root)
    if args.folder:
        app.scan_inputs([args.folder])
    root.mainloop()
