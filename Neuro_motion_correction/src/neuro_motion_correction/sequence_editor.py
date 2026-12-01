"""Build an ordered registration recipe with editable settings for each stage."""

from dataclasses import replace
from tkinter import messagebox, simpledialog, ttk

from .backends.catalog import missing_runtime
from .motion_correction_methods import PIPELINES
from .registration import Settings
import tkinter as tk


PARAMETERS = {"max_shift": "Max shift (px)", "patch_size": "Patch size (px)",
              "local_limit": "Max local residual (px)"}


class StageSettings(simpledialog.Dialog):
    def __init__(self, parent, stage):
        self.stage = stage
        self.fields = {}
        super().__init__(parent, title=stage.pipeline.label)

    def body(self, panel):
        for key in self.stage.pipeline.parameters:
            row = len(self.fields)
            ttk.Label(panel, text=PARAMETERS[key]).grid(row=row, column=0, sticky="w")
            field = ttk.Entry(panel, width=12)
            field.insert(0, str(getattr(self.stage, key)))
            field.grid(row=row, column=1, padx=5, pady=3)
            self.fields[key] = field
        if self.stage.pipeline.uses_template:
            row = len(self.fields)
            ttk.Label(panel, text="Template").grid(row=row, column=0, sticky="w")
            field = ttk.Combobox(panel, state="readonly", values=("sample mean", "first frame"))
            field.set(self.stage.template)
            field.grid(row=row, column=1)
            self.fields["template"] = field
        return next(iter(self.fields.values()), None)

    def validate(self):
        try:
            changes = {k: field.get() if k == "template" else float(field.get()) for k, field in self.fields.items()}
            candidate = replace(self.stage, **changes)
            candidate.validate()
            self.result = replace(candidate, **{k: int(changes[k]) for k in changes if k != "template"})
            return True
        except ValueError as exc:
            messagebox.showerror("Stage settings", str(exc), parent=self)
            return False


class SequenceEditor(simpledialog.Dialog):
    def __init__(self, parent, stages):
        self.stages = list(stages)
        super().__init__(parent, title="Edit method sequence")

    def body(self, panel):
        ttk.Label(panel, text="Each stage uses the corrected frames from the stage above it.").pack(anchor="w", pady=5)
        self.table = ttk.Treeview(panel, columns=("stage", "method", "group"), show="headings",
                                  height=6, selectmode="browse")
        for key, label, width in (("stage", "Stage", 45), ("method", "Method", 235), ("group", "Type", 65)):
            self.table.heading(key, text=label)
            self.table.column(key, width=width)
        self.table.pack(fill="both", expand=True)
        bar = ttk.Frame(panel)
        bar.pack(fill="x", pady=5)
        add = ttk.Menubutton(bar, text="Add stage ▾")
        menu = tk.Menu(add, tearoff=False)
        add.configure(menu=menu)
        for group in ("Global", "Local"):
            sub = tk.Menu(menu, tearoff=False)
            menu.add_cascade(label=group, menu=sub)
            for key, method in PIPELINES.items():
                if method.group == group:
                    issue = missing_runtime(method.engine)
                    sub.add_command(label=method.label if not issue else f"{method.label} ({issue})",
                                    state="disabled" if issue else "normal", command=lambda k=key: self.add(k))
        add.pack(side="left")
        self.actions = []
        for title, command in (("Move up", lambda: self.move(-1)), ("Move down", lambda: self.move(1)),
                               ("Settings…", self.edit), ("Remove", self.remove)):
            button = ttk.Button(bar, text=title, command=command)
            button.pack(side="left")
            self.actions.append(button)
        self.table.bind("<<TreeviewSelect>>", self.controls)
        self.table.bind("<Double-1>", lambda _: self.edit())
        self.refresh(0)
        return self.table

    def refresh(self, index):
        self.table.delete(*self.table.get_children())
        for i, stage in enumerate(self.stages):
            self.table.insert("", "end", iid=str(i), values=(i + 1, stage.pipeline.label, stage.pipeline.group))
        if self.stages:
            key = str(min(index, len(self.stages) - 1))
            self.table.selection_set(key)
            self.table.see(key)
        self.controls()

    def index(self):
        rows = self.table.selection()
        return int(rows[0]) if rows else -1

    def controls(self, *_):
        i = self.index()
        editable = i >= 0 and (self.stages[i].pipeline.parameters or self.stages[i].pipeline.uses_template)
        for btn, enabled in zip(self.actions, (i > 0, 0 <= i < len(self.stages)-1, editable, i >= 0)):
            btn.state(["!disabled" if enabled else "disabled"])

    def add(self, method):
        self.stages.append(Settings(method=method))
        self.refresh(len(self.stages) - 1)

    def move(self, direction):
        i = self.index()
        dest = i + direction
        if i >= 0 and 0 <= dest < len(self.stages):
            self.stages.insert(dest, self.stages.pop(i))
            self.refresh(dest)

    def remove(self):
        i = self.index()
        if i >= 0:
            self.stages.pop(i)
            self.refresh(i)

    def edit(self):
        i = self.index()
        if i >= 0 and self.actions[2].instate(["!disabled"]):
            result = StageSettings(self, self.stages[i]).result
            if result is not None:
                self.stages[i] = result

    def apply(self):
        self.result = tuple(self.stages)
