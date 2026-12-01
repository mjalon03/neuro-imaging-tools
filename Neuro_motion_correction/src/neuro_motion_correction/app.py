"""Trial and batch motion correction for fluorescence recordings."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from queue import Empty, SimpleQueue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from neuro_processor.catalog import PageCache, discover_inputs
from neuro_processor.picker import choose_recording_paths

from .evaluation import open_comparisons
from .review_window import ReviewWindow
from .preview import PreviewWindow
from .backends.catalog import missing_runtime
from .motion_correction_methods import PIPELINES
from .pipeline import channel_selection, correct
from .registration import Settings
from .trials import Trial
from .sequence_editor import SequenceEditor


class Cancelled(Exception):
    pass


def recording_table(parent, columns, height, selectmode):
    frame = ttk.Frame(parent)
    frame.pack(fill="both", expand=True)
    tree = ttk.Treeview(frame, columns=[key for key, _, _ in columns], show="headings",
                        selectmode=selectmode, height=height)
    for key, title, width in columns:
        tree.heading(key, text=title)
        tree.column(key, width=width, minwidth=45)
    scroll = ttk.Scrollbar(frame, command=tree.yview)
    tree.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    tree.pack(side="left", fill="both", expand=True)
    return tree


class App:
    def __init__(self, root):
        self.root = root
        root.title("Neuro Motion Correction")
        root.geometry("1000x760")
        root.minsize(860, 680)
        self.cache = PageCache()
        self.groups = {}
        self.targets = {}
        self.events = SimpleQueue()
        self.stop = threading.Event()
        self.busy = False
        self.closing = False
        self.location = Path.cwd()
        self.trials = {}
        self.completed_runs = []
        self.running_trial_key = None
        self.results = {}
        self.pilot_key = None
        self.trial_detail = tk.StringVar()
        self.mode = tk.StringVar(value="independent")
        self.reference = tk.StringVar()
        available = [key for key, method in PIPELINES.items() if not missing_runtime(method.engine)]
        default = next(iter(available), None)
        self.workflow_mode = tk.StringVar(value="compare")
        self.sequence = ()
        self.methods = {key: tk.BooleanVar(value=key == default) for key in PIPELINES}
        self.template = tk.StringVar(value="sample mean")
        self.limit = tk.StringVar(value="8")
        self.patch = tk.StringVar(value="64")
        self.local = tk.StringVar(value="3")
        self.first = tk.StringVar(value="1")
        self.last = tk.StringVar()
        self.output = tk.StringVar()
        self.status = tk.StringVar(value="Add recording folders or TIFF files.")
        self.info = tk.StringVar()
        self.issues = []
        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)

        bar = ttk.Frame(main)
        bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(bar, text="Recordings", font=("TkDefaultFont", 15, "bold")).pack(side="left")
        self.import_btn = ttk.Button(bar, text="Add recordings…", command=self.choose)
        self.import_btn.pack(side="right")
        self.issue_btn = ttk.Button(bar, text="Scan issues", command=self.show_issues)
        self.issue_btn.pack(side="right", padx=6)
        ttk.Button(bar, text="Select all", command=self.select_all).pack(side="left", padx=8)
        ttk.Button(bar, text="Run details…", command=self.run_details).pack(side="left")
        table = ttk.Frame(main)
        table.grid(row=1, column=0, sticky="nsew", pady=(5, 2))
        self.records = recording_table(table, [
            ("name", "Recording", 175), ("channels", "Channels", 80), ("frames", "Frames / channel", 110),
            ("size", "Width × height", 105), ("folder", "Folder", 225), ("status", "Last run", 115),
        ], 5, "extended")
        self.records.bind("<<TreeviewSelect>>", self.selection_changed)
        ttk.Label(main, textvariable=self.info).grid(row=2, column=0, sticky="w")
        self.tabs = ttk.Notebook(main)
        self.tabs.grid(row=3, column=0, sticky="ew", pady=6)
        self.try_tab = ttk.Frame(self.tabs, padding=8)
        self.compare_tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(self.try_tab, text="Run a trial")
        self.tabs.add(self.compare_tab, text="Compare & apply")
        channels = ttk.LabelFrame(self.try_tab, text="Trial channels", padding=6)
        channels.pack(fill="x")
        modes = ttk.Frame(channels)
        modes.pack(anchor="w")
        for value, label in (("independent", "Estimate each channel separately"), ("shared", "Use one reference channel")):
            ttk.Radiobutton(modes, text=label, value=value, variable=self.mode, command=self.controls).pack(side="left")
        ref = ttk.Frame(channels)
        ref.pack(anchor="w", pady=4)
        ttk.Label(ref, text="Estimate motion from").pack(side="left")
        self.ref_box = ttk.Combobox(ref, textvariable=self.reference, width=14)
        self.ref_box.pack(side="left", padx=6)
        ttk.Label(channels, text="Write corrected channels").pack(anchor="w", pady=(6, 0))
        self.target_bar = ttk.Frame(channels)
        self.target_bar.pack(fill="x")
        options = ttk.LabelFrame(self.try_tab, text="Trial settings", padding=6)
        options.pack(fill="x", pady=4)
        flow = ttk.Frame(options)
        flow.pack(anchor="w", pady=(0, 5))
        ttk.Label(flow, text="Method workflow").pack(side="left", padx=(0, 8))
        for value, label in (("compare", "Compare separately"), ("sequence", "Run in sequence")):
            ttk.Radiobutton(flow, text=label, variable=self.workflow_mode, value=value,
                            command=self.change_workflow).pack(side="left")
        self.sequence_bar = ttk.Frame(options)
        ttk.Button(self.sequence_bar, text="Edit sequence…", command=self.edit_sequence).pack(side="left")
        self.sequence_label = ttk.Label(self.sequence_bar, wraplength=655)
        self.sequence_label.pack(side="left", padx=8)
        line = self.method_line = ttk.Frame(options)
        line.pack(anchor="w")
        def combo(parent, label, variable, choices, width=16):
            ttk.Label(parent, text=label).pack(side="left")
            box = ttk.Combobox(parent, textvariable=variable, values=choices, state="readonly", width=width)
            box.pack(side="left", padx=(5, 14))
            return box
        self.method_button = ttk.Menubutton(line)
        self.method_button.pack(side="left", padx=(0,12))
        menu = tk.Menu(self.method_button, tearoff=False)
        self.method_button.configure(menu=menu)
        for group in ("Global", "Local"):
            submenu = tk.Menu(menu, tearoff=False)
            menu.add_cascade(label=group, menu=submenu)
            for key, workflow in PIPELINES.items():
                if workflow.group == group:
                    issue = missing_runtime(workflow.engine)
                    title = f"{workflow.label} ({issue})" if issue else workflow.label
                    submenu.add_checkbutton(label=title, variable=self.methods[key], command=self.controls,
                                            state="disabled" if issue else "normal")
        self.template_box = combo(line, "App template", self.template, ("sample mean", "first frame"))
        params = self.params_line = ttk.Frame(options)
        params.pack(anchor="w", pady=5)
        def entry(parent, label, var):
            ttk.Label(parent, text=label).pack(side="left")
            box = ttk.Entry(parent, textvariable=var, width=7)
            box.pack(side="left", padx=(4, 12))
            return box
        self.limit_box = entry(params, "Max shift (px)", self.limit)
        self.patch_box = entry(params, "Patch size (px)", self.patch)
        self.local_box = entry(params, "Max local residual (px)", self.local)
        span = self.span_line = ttk.Frame(options)
        span.pack(anchor="w")
        entry(span, "First frame", self.first)
        entry(span, "Last frame (blank = end)", self.last)
        self.run_btn = ttk.Button(self.try_tab, text="Run trial on selected recording", command=self.run)
        self.run_btn.pack(anchor="w")
        trialbar = ttk.Frame(self.compare_tab)
        trialbar.pack(fill="x", pady=(0, 4))
        ttk.Label(trialbar, text="Completed trials").pack(side="left")
        self.load_btn = ttk.Button(trialbar, text="Load saved trial…", command=self.load_trial)
        self.load_btn.pack(side="right")
        self.open_btn = ttk.Button(trialbar, text="Open trial folder", command=self.open_trial)
        self.open_btn.pack(side="right", padx=4)
        self.evaluate_btn = ttk.Button(trialbar, text="Evaluate selected…", command=self.evaluate)
        self.evaluate_btn.pack(side="right", padx=4)
        self.preview_btn = ttk.Button(trialbar, text="Preview raw & corrected…", command=self.preview_selected)
        self.preview_btn.pack(side="right", padx=4)
        self.history = recording_table(self.compare_tab, [
            ("number", "Trial", 45), ("recording", "Recording", 125), ("method", "Pipeline", 170), ("span", "Trial frames", 80),
            ("correlation", "Mean correlation before → after", 210), ("fallback", "Fallbacks", 65),
            ("area", "Min. valid area", 92),
        ], 5, "extended")
        self.history.bind("<<TreeviewSelect>>", self.controls)
        ttk.Label(self.compare_tab, textvariable=self.trial_detail, wraplength=810).pack(anchor="w", pady=5)
        self.apply_btn = ttk.Button(self.compare_tab, command=self.apply_trial)
        self.apply_btn.pack(anchor="w", pady=3)
        output = ttk.Frame(main)
        output.grid(row=5, column=0, sticky="ew", pady=8)
        ttk.Label(output, text="Output folder").pack(side="left")
        ttk.Entry(output, textvariable=self.output).pack(side="left", fill="x", expand=True, padx=5)
        ttk.Button(output, text="Choose…", command=self.choose_output).pack(side="left")
        actions = ttk.Frame(main)
        actions.grid(row=6, column=0, sticky="w")
        self.cancel_btn = ttk.Button(actions, text="Cancel", command=self.stop.set)
        self.cancel_btn.pack(side="left", padx=6)
        self.progress = ttk.Progressbar(main)
        self.progress.grid(row=7, column=0, sticky="ew", pady=7)
        ttk.Label(main, textvariable=self.status, wraplength=710).grid(row=8, column=0, sticky="w")
        self.controls()
        self.poll_id = root.after(80, self.poll)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def change_workflow(self):
        if self.workflow_mode.get() == "sequence":
            self.method_line.pack_forget()
            self.params_line.pack_forget()
            self.sequence_bar.pack(anchor="w", before=self.span_line, pady=4)
        else:
            self.sequence_bar.pack_forget()
            self.method_line.pack(anchor="w", before=self.span_line)
            self.params_line.pack(anchor="w", before=self.span_line, pady=5)
        self.controls()

    def edit_sequence(self):
        result = SequenceEditor(self.root, self.sequence).result
        if result is not None:
            self.sequence = result
            self.controls()

    def controls(self, *_):
        shared = self.mode.get() == "shared"
        self.ref_box.configure(state="readonly" if shared else "disabled")
        selected = [key for key, var in self.methods.items() if var.get()]
        label = PIPELINES[selected[0]].label if len(selected) == 1 else f"{len(selected)} methods"
        self.method_button.configure(text=f"Trial methods · {label}")
        self.template_box.configure(state="readonly" if any(
            PIPELINES[k].uses_template for k in selected) else "disabled")
        parameters = {p for k in selected for p in PIPELINES[k].parameters}
        self.limit_box.configure(state="normal" if "max_shift" in parameters else "disabled")
        for widget, key in ((self.patch_box, "patch_size"), (self.local_box, "local_limit")):
            widget.configure(state="normal" if key in parameters else "disabled")
        self.import_btn.state(["disabled" if self.busy else "!disabled"])
        keys = self.records.selection()
        chained = self.workflow_mode.get() == "sequence"
        self.sequence_label.configure(text=" → ".join(s.pipeline.label for s in self.sequence) or "Add a method to begin.")
        self.run_btn.configure(text="Run sequence on selected recording" if chained else "Run trials on selected recording")
        can_run = (self.sequence if chained else selected) and not self.busy and len(keys) == 1 and any(v.get() for v in self.targets.values())
        self.run_btn.state(["!disabled" if can_run else "disabled"])
        self.cancel_btn.state(["!disabled" if self.busy else "disabled"])
        trial = self.selected_trial()
        self.apply_btn.configure(text=f"Apply trial to {len(keys)} full recording(s)")
        self.apply_btn.state(["!disabled" if keys and trial and not trial.review_only and not self.busy else "disabled"])
        history = self.history.selection()
        self.preview_btn.state(["!disabled" if history and not self.busy else "disabled"])
        self.evaluate_btn.state(["!disabled" if (history or len(keys) == 1) and not self.busy else "disabled"])
        self.open_btn.state(["!disabled" if trial else "disabled"])
        self.load_btn.state(["disabled" if self.busy else "!disabled"])
        if trial and trial.review_only:
            self.trial_detail.set(f"{trial.method_label} · Saved output available for comparison.")
        elif trial and trial.stages:
            self.trial_detail.set(f"{trial.method_label} · {trial.reference or 'Independent channels'} · "
                                  f"Outputs {', '.join(trial.targets)}")
        elif trial:
            settings = trial.settings
            source = f"Shared reference {trial.reference}" if trial.reference else "Independent channels"
            params = sorted(settings.pipeline.parameters)
            values = ", ".join(f"{key.replace('_', ' ')} {getattr(settings, key)} px" for key in params)
            template = settings.template if settings.pipeline.uses_template else "upstream template"
            self.trial_detail.set(f"{source} · Outputs {', '.join(trial.targets)} · {template} · {values}")
        else:
            self.trial_detail.set("Select trial rows to evaluate together. Select one trial to apply its settings.")

    def select_all(self):
        self.records.selection_set(self.records.get_children())

    def selected_trial(self):
        rows = self.history.selection()
        return self.trials[rows[0]] if len(rows) == 1 else None

    def selection_changed(self, *_, refresh=False):
        rows = self.records.selection()
        key = rows[0] if len(rows) == 1 else None
        self.info.set(f"{len(rows)} selected · Select one recording for a trial or multiple for batch processing.")
        if refresh or key != self.pilot_key:
            self.pilot_key = key
            self.populate()
        self.controls()

    def populate(self):
        group = self.groups.get(self.pilot_key, {})
        for widget in self.target_bar.winfo_children():
            widget.destroy()
        self.targets = {}
        for i, ch in enumerate(sorted(group)):
            var = tk.BooleanVar(value=True)
            self.targets[ch] = var
            ttk.Checkbutton(self.target_bar, text=ch, variable=var, command=self.controls).grid(row=i//8, column=i%8)
        self.ref_box.configure(values=tuple(sorted(group)))
        self.reference.set(next(iter(sorted(group)), ""))
        if group:
            self.first.set("1")
            self.last.set(str(min(200, min(len(track.frames) for track in group.values()))))

    def choose(self):
        paths = choose_recording_paths(self.root, self.location)
        if paths:
            self.location = paths[0].parent
            self.scan(paths)

    def scan(self, paths):
        previous = tuple(t for group in self.groups.values() for t in group.values())
        def report(message):
            self.check_cancel()
            self.events.put(("status", message))
        self.start("scan", lambda: discover_inputs(paths, report, self.cache, previous), "Inspecting TIFFs…")

    def choose_output(self):
        path = filedialog.askdirectory(parent=self.root)
        if path:
            self.output.set(path)
        return path

    def show_issues(self):
        messagebox.showinfo("Scan issues", "\n".join(self.issues) or "No issues recorded.", parent=self.root)

    def check_shared_pairing(self, jobs, targets, reference, start=1, end=None):
        """Return the recording keys approved for index pairing, or None to stop."""
        incomplete = {}
        if reference is None:
            return set()
        for key, tracks in jobs:
            by_channel = {t.channel: t for t in tracks}
            try:
                _, missing = channel_selection(by_channel, targets, reference, start, end)
            except ValueError as exc:
                messagebox.showerror("Shared motion correction stopped", f"{key}\n{exc}", parent=self.root)
                return None
            if missing:
                incomplete[key] = missing
        if incomplete:
            detail = "\n\n".join(f"{key}\n" + "\n".join(gaps) for key, gaps in incomplete.items())
            if not messagebox.askyesno(
                "Confirm channel pairing",
                "Have you verified that these channels were recorded in sync on the same pixel grid?",
                detail=f"Missing metadata:\n{detail}\n\nChoose Yes to pair frames by index for this run.",
                default=messagebox.NO, parent=self.root,
            ):
                return None
        return set(incomplete)

    def run(self):
        try:
            keys = self.records.selection()
            if self.busy or len(keys) != 1:
                return
            key = keys[0]
            tracks = list(self.groups[key].values())
            targets = [c for c, var in self.targets.items() if var.get()]
            ref = self.reference.get() if self.mode.get() == "shared" else None
            runs = []
            chained = self.workflow_mode.get() == "sequence"
            if chained:
                if self.sequence:
                    runs.append(self.sequence)
            else:
                for method, var in self.methods.items():
                    if not var.get():
                        continue
                    params = PIPELINES[method].parameters
                    setting = Settings(method=method, template=self.template.get(),
                                       max_shift=float(self.limit.get()) if "max_shift" in params else 8,
                                       patch_size=int(self.patch.get()) if "patch_size" in params else 64,
                                       local_limit=float(self.local.get()) if "local_limit" in params else 3)
                    setting.validate()
                    runs.append((setting,))
            if not runs:
                return
            start, end = int(self.first.get() or 1), int(self.last.get()) if self.last.get().strip() else None
            approved = self.check_shared_pairing([(key, tracks)], targets, ref, start, end)
            if approved is None:
                return
            dest = self.output.get().strip() or self.choose_output()
            if not dest:
                return
            def work():
                saved = 0
                errors = []
                for index, stages in enumerate(runs):
                    self.check_cancel()
                    label = " → ".join(stage.pipeline.label for stage in stages)
                    options = {"stages": stages} if chained else {"settings": stages[0]}
                    def notify(n, total, msg):
                        self.events.put(("progress", (index + n / total, len(runs),
                                         f"{label} · {msg}")))
                    try:
                        folder = correct(tracks, targets, dest, reference=ref, start=start, end=end, **options,
                                         index_pairing=key in approved, cache=self.cache, notify=notify, cancel=self.check_cancel)
                        trial = Trial.load(folder / "motion.json")
                    except Cancelled:
                        raise
                    except Exception as exc:
                        errors.append(f"{label}: {exc}")
                    else:
                        self.events.put(("trial_saved", trial))
                        saved += 1
                return key, saved, errors
            self.running_trial_key = key
            self.row_result(key, "Running trial", "Trial in progress.")
            self.start("trial", work, "Starting trial…")
        except (ValueError, KeyError) as exc:
            messagebox.showerror("Motion correction", str(exc), parent=self.root)

    def add_trial(self, trial):
        key = str(trial.path)
        self.trials[key] = trial
        if not self.history.exists(key):
            self.history.insert("", "end", iid=key, values=(len(self.trials), trial.recording, trial.method_label, trial.span,
                                trial.qc, trial.fallback, f"{trial.valid_area:.1%}"))
        self.history.selection_set(key)
        self.history.see(key)
        self.tabs.select(self.compare_tab)

    def load_trial(self):
        path = filedialog.askopenfilename(parent=self.root, title="Select a saved motion.json",
                                          filetypes=[("Motion manifest", "*.json")])
        if path:
            try:
                self.add_trial(Trial.load(path))
            except (ValueError, OSError) as exc:
                messagebox.showerror("Load trial", str(exc), parent=self.root)

    def open_trial(self):
        trial = self.selected_trial()
        if trial:
            folder = trial.path.parent
            try:
                if sys.platform == "win32":
                    os.startfile(str(folder))
                else:
                    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])
            except OSError as exc:
                messagebox.showerror("Open trial folder", str(exc), parent=self.root)

    def preview_selected(self):
        trials = [self.trials[key] for key in self.history.selection()]
        if trials:
            PreviewWindow(self.root, trials)

    def evaluate(self):
        selected = [self.trials[key] for key in self.history.selection()]
        paths = [trial.path for trial in selected]
        labels = {
            trial.path: f"Trial {self.history.set(str(trial.path), 'number')} · {trial.method_label} · "
                        f"{trial.reference or 'independent'}"
            for trial in selected
        }
        keys = self.records.selection()
        tracks = list(self.groups[keys[0]].values()) if len(keys) == 1 else []
        def work():
            # A selected batch target can be unrelated to the trials under review.
            source_tracks = tracks
            if paths and tracks:
                source = json.loads(paths[0].read_text(encoding="utf-8"))
                if (source["recording"], source["source_directory"]) != (tracks[0].name, str(tracks[0].folder)):
                    source_tracks = []
            cache = PageCache()
            try:
                reviews = open_comparisons(paths, cache, source_tracks, labels)
                self.check_cancel()
                return reviews
            finally:
                cache.close()
        self.start("review", work, "Matching acquisition frames and output channels…")

    def run_details(self):
        rows = self.records.selection()
        details = [f"{key}\n{self.results.get(key, 'No completed run in this session.')}" for key in rows]
        messagebox.showinfo("Run details", "\n\n".join(details) or "Select a recording.", parent=self.root)

    def apply_trial(self):
        trial = self.selected_trial()
        jobs = [(key, list(self.groups[key].values())) for key in self.records.selection()]
        if self.busy or not trial or trial.review_only or not jobs:
            return
        approved = self.check_shared_pairing(jobs, trial.targets, trial.reference)
        if approved is None:
            return
        dest = self.output.get().strip() or self.choose_output()
        if not dest:
            return

        def work():
            saved = 0
            failed = 0
            for index, (key, tracks) in enumerate(jobs, 1):
                self.check_cancel()
                def notify(n, total, msg):
                    self.events.put(("progress", (index - 1 + n / total, len(jobs),
                                    f"{index}/{len(jobs)} · {tracks[0].name} · {msg}")))
                self.events.put(("row", (key, "Processing", "Full recording in progress.")))
                try:
                    result = trial.apply(tracks, dest, index_pairing=key in approved, cache=self.cache,
                                         notify=notify, cancel=self.check_cancel)
                    completed = Trial.load(result / "motion.json")
                except Cancelled:
                    self.events.put(("row", (key, "Cancelled", "Cancelled during this recording.")))
                    raise
                except Exception as exc:
                    failed += 1
                    self.events.put(("row", (key, "Failed", str(exc))))
                else:
                    saved += 1
                    self.events.put(("trial_saved", completed))
                    self.events.put(("row", (key, "Saved", str(result))))
            return f"Batch finished · {saved} saved · {failed} failed. Select a row and open Run details for its result."

        self.start("batch", work, "Applying selected trial settings…")

    def row_result(self, key, status, detail):
        self.results[key] = detail
        self.records.set(key, "status", status)

    def check_cancel(self):
        if self.stop.is_set():
            raise Cancelled()

    def start(self, kind, work, message):
        self.busy = True
        self.completed_runs.clear()
        self.stop.clear()
        self.status.set(message)
        self.controls()
        self.progress.configure(value=0, maximum=100, mode="indeterminate" if kind=="scan" else "determinate")
        if kind == "scan":
            self.progress.start(40)
        def worker():
            try:
                self.events.put((kind, work()))
            except Cancelled:
                self.events.put(("cancel", None))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        try:
            while True:
                event, data = self.events.get_nowait()
                if event == "status":
                    self.status.set(data)
                    continue
                if event == "progress":
                    n, total, msg = data
                    self.progress.configure(value=n, maximum=total)
                    self.status.set(msg)
                    continue
                if event == "trial_saved":
                    self.add_trial(data)
                    self.completed_runs.append(data)
                    continue
                if event == "row":
                    self.row_result(*data)
                    continue
                if str(self.progress.cget("mode")) == "indeterminate":
                    self.progress.stop()
                self.progress.configure(mode="determinate")
                self.busy = False
                if self.closing:
                    self.close()
                    return
                if event == "scan":
                    (tracks, self.issues), roots = data
                    self.update_recordings(tracks, roots)
                    self.status.set(f"Loaded {len(self.groups)} recording(s). Scan issues: {len(self.issues)}.")
                elif event == "review":
                    ReviewWindow(self.root, data)
                    self.status.set("Opened matched-frame evaluation.")
                elif event == "trial":
                    key, saved, errors = data
                    summary = f"{saved} trial(s) saved · {len(errors)} failed"
                    detail = "\n\n".join(errors)
                    self.row_result(key, summary, detail or summary)
                    self.status.set(summary)
                    if errors:
                        messagebox.showerror("Trial results", detail, parent=self.root)
                elif event == "batch":
                    self.status.set(data)
                elif event == "cancel":
                    if self.running_trial_key:
                        self.row_result(self.running_trial_key, "Cancelled", "Trial cancelled.")
                    self.status.set("Cancelled.")
                else:
                    if self.running_trial_key:
                        self.row_result(self.running_trial_key, "Failed", str(data))
                    self.status.set("Stopped.")
                    messagebox.showerror("Motion correction", data, parent=self.root)
                self.running_trial_key = None
                self.controls()
                if self.completed_runs:
                    PreviewWindow(self.root, self.completed_runs)
                    self.completed_runs.clear()
        except Empty:
            pass
        self.poll_id = self.root.after(80, self.poll)

    def update_recordings(self, tracks, roots):
        selection = self.records.selection()
        for key, group in list(self.groups.items()):
            if any(next(iter(group.values())).folder.is_relative_to(r) for r in roots):
                del self.groups[key]
        added = []
        for track in tracks:
            key = f"{track.name}  ·  {track.folder}"
            self.groups.setdefault(key, {})[track.channel] = track
            added.append(key)
            self.issues.extend(f"{track.name} {track.channel}: {w}" for w in track.warnings)
        for key in self.records.get_children():
            if key not in self.groups:
                self.records.delete(key)
                self.results.pop(key, None)
        for key, group in sorted(self.groups.items()):
            ordered = [group[ch] for ch in sorted(group)]
            first = ordered[0]
            frames = ", ".join(dict.fromkeys(f"{len(t.frames):,}" for t in ordered))
            sizes = ", ".join(dict.fromkeys(f"{t.shape[1]} × {t.shape[0]}" for t in ordered))
            values = (first.name, ", ".join(t.channel for t in ordered), frames, sizes, str(first.folder))
            if self.records.exists(key):
                self.records.item(key, values=(*values, self.records.set(key, "status")))
            else:
                self.records.insert("", "end", iid=key, values=(*values, "Ready"))
        keep = [key for key in selection if key in self.groups]
        self.records.selection_set(keep or added[:1])
        self.selection_changed(refresh=True)

    def close(self):
        if self.busy:
            self.stop.set()
            self.closing = True
        else:
            self.cache.close()
            self.root.after_cancel(self.poll_id)
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="Recording folders or TIFF files")
    args = parser.parse_args()
    root = tk.Tk()
    app = App(root)
    if args.inputs:
        app.scan(args.inputs)
    root.mainloop()
