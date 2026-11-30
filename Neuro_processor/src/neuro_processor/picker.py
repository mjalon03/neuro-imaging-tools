"""Select TIFFs and directories in one dialog."""

import os
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox, ttk

from .catalog import TIFF


def choose_recording_paths(parent, initial):
    if sys.platform == "darwin":
        from AppKit import NSModalResponseOK, NSOpenPanel, NSURL

        panel = NSOpenPanel.openPanel()
        panel.setTitle_("Add recordings")
        panel.setCanChooseDirectories_(True)
        panel.setCanChooseFiles_(True)
        panel.setAllowsMultipleSelection_(True)
        panel.setAllowedFileTypes_(sorted(ext.lstrip(".") for ext in TIFF))
        panel.setDirectoryURL_(NSURL.fileURLWithPath_isDirectory_(str(initial), True))
        if panel.runModal() == NSModalResponseOK:
            return tuple(Path(url.path()) for url in panel.URLs())
        return ()

    dialog = RecordingPicker(parent, initial)
    dialog.wait_visibility()
    dialog.grab_set()
    parent.wait_window(dialog)
    return dialog.result


class RecordingPicker(tk.Toplevel):
    def __init__(self, parent, initial):
        super().__init__(parent)
        self.title("Add recordings")
        self.transient(parent)
        self.geometry("680x480")
        self.minsize(440, 320)
        self.result = ()
        self.paths = {}
        self.location = tk.StringVar(self, value=str(initial))
        body = ttk.Frame(self, padding=12)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)
        locations = [str(initial), str(Path.home()), Path.home().anchor]
        if sys.platform == "darwin":
            locations.append("/Volumes")
        elif hasattr(os, "listdrives"):
            locations.extend(os.listdrives())
        bar = ttk.Frame(body)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(bar, text="Location").pack(side="left", padx=(0, 6))
        entry = ttk.Combobox(bar, textvariable=self.location, values=list(dict.fromkeys(locations)))
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", lambda event: self.browse())
        entry.bind("<<ComboboxSelected>>", lambda event: self.browse())
        ttk.Button(bar, text="Go", command=self.browse).pack(side="left", padx=(6, 0))
        modifier = "⌘" if sys.platform == "darwin" else "Ctrl"
        ttk.Label(body, text=f"Select folders or TIFFs. Hold {modifier} to select multiple items, or Shift for a range.").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=8)
        self.tree = ttk.Treeview(body, show="tree", selectmode="extended")
        self.tree.grid(row=2, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(body, command=self.tree.yview)
        scroll.grid(row=2, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewOpen>>", lambda event: self.expand(self.tree.focus()))
        self.tree.bind("<<TreeviewSelect>>", self.selection_changed)
        footer = ttk.Frame(body)
        footer.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.count = ttk.Label(footer, text="0 selected")
        self.count.pack(side="left")
        self.add = ttk.Button(footer, text="Add selected", command=self.accept, state="disabled")
        self.add.pack(side="right")
        ttk.Button(footer, text="Cancel", command=self.destroy).pack(side="right", padx=6)
        self.bind("<Escape>", lambda event: self.destroy())
        self.tree.bind("<Return>", lambda event: self.accept())
        self.browse()
        self.tree.focus_set()

    def insert(self, parent, path, folder):
        row = self.tree.insert(parent, "end", text=path.name if parent else str(path))
        self.paths[row] = path
        if folder:
            self.tree.insert(row, "end", tags=("unloaded",))
        return row

    def expand(self, row):
        children = self.tree.get_children(row)
        if not children or "unloaded" not in self.tree.item(children[0], "tags"):
            return
        try:
            with os.scandir(self.paths[row]) as entries:
                items = []
                for entry in entries:
                    if entry.name.startswith("."):
                        continue
                    folder = entry.is_dir()
                    path = Path(entry.path)
                    if folder or path.suffix.lower() in TIFF:
                        items.append((not folder, entry.name.casefold(), path))
        except OSError as exc:
            messagebox.showerror("Open folder", str(exc), parent=self)
            return
        self.tree.delete(children[0])
        for is_file, _, path in sorted(items):
            self.insert(row, path, not is_file)

    def browse(self):
        path = Path(self.location.get()).expanduser()
        if not path.is_dir():
            messagebox.showerror("Open folder", f"Folder unavailable: {path}", parent=self)
            return
        path = path.resolve()
        self.location.set(str(path))
        # Keep earlier locations in the tree so a batch may span drives or folders.
        row = next((r for r in self.tree.get_children() if self.paths[r] == path), None)
        if row is None:
            row = self.insert("", path, True)
        self.expand(row)
        self.tree.item(row, open=True)
        self.tree.see(row)

    def selection_changed(self, event=None):
        total = len(self.selection())
        self.count.configure(text=f"{total} selected")
        self.add.configure(state="normal" if total else "disabled")

    def selection(self):
        return tuple(dict.fromkeys(self.paths[r] for r in self.tree.selection() if r in self.paths))

    def accept(self):
        selected = self.selection()
        if selected:
            self.result = selected
            self.destroy()
