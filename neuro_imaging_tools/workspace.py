"""Recording navigation, live channel visibility and per-channel editing."""

from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageDraw, ImageTk

from .recordings import Recording, discover, natural
from .viewer import Viewer


PAPER = "#dedede"
RAIL = "#d2d2d2"
INK = "#242424"
MUTED = "#505050"
HOVER = "#c7c7c7"
SELECTED = "#b8b8b8"


def configure_styles(root):
    style = ttk.Style(root)
    if "neuro-gray" not in style.theme_names():
        platform_theme = style.theme_use()
        settings = {}

        def copy_elements(layout):
            for element, options in layout:
                settings[element] = {"element create": ("from", platform_theme, element)}
                copy_elements(options.get("children", []))

        for widget in ("Horizontal.TScale", "Vertical.TScrollbar"):
            layout = style.layout(widget)
            copy_elements(layout)
            settings[widget] = {"layout": layout}
        style.theme_create("neuro-gray", parent="clam", settings=settings)
    style.theme_use("neuro-gray")
    style.configure(".", background=PAPER, foreground=INK, font="TkDefaultFont")
    style.configure("TButton", background="#e8e8e8", borderwidth=0, padding=(9, 5))
    style.map("TButton", background=[("pressed", SELECTED), ("active", HOVER)])
    for prefix, bg in (("Rail", RAIL), ("Main", PAPER), ("Chosen", SELECTED)):
        style.configure(f"{prefix}.TFrame", background=bg)
        style.configure(f"{prefix}.TLabel", background=bg)
        style.configure(f"{prefix}.TButton", background=bg, anchor="w", padding=(10, 7),
                        relief="flat", borderwidth=0)
        style.map(f"{prefix}.TButton", background=[("active", HOVER)])
        style.configure(f"Eye.{prefix}.TButton", padding=(5, 3), anchor="center")
    style.configure("Heading.Rail.TLabel", foreground=MUTED, background=RAIL, font="TkHeadingFont")
    style.configure("Muted.Rail.TLabel", foreground=MUTED, background=RAIL, font="TkSmallCaptionFont")
    style.configure("Mode.Toolbutton", anchor="center", padding=(15, 6), background=RAIL)
    style.map("Mode.Toolbutton", background=[("selected", SELECTED), ("active", HOVER)])
    for widget in ("TEntry", "TSpinbox", "TCombobox"):
        style.configure(widget, fieldbackground="#ededed", bordercolor="#a8a8a8")
    style.map("TCombobox", fieldbackground=[("readonly", "#ededed")])
    style.configure("TMenubutton", padding=(9, 5), borderwidth=0, background=RAIL)


def visibility_icon(root, visible):
    image = Image.new("RGBA", (88, 72))
    draw = ImageDraw.Draw(image)
    color = INK if visible else MUTED
    outline = [(6, 36), (16, 25), (28, 17), (38, 14), (50, 14), (60, 17),
               (72, 25), (82, 36), (72, 47), (60, 55), (50, 58), (38, 58),
               (28, 55), (16, 47), (6, 36)]
    draw.line(outline, fill=color, width=6, joint="curve")
    draw.ellipse((32, 24, 56, 48), fill=color)
    if not visible:
        draw.line((11, 4, 77, 67), fill=(0, 0, 0, 0), width=15)
        draw.line((11, 4, 77, 67), fill=color, width=6)
    return ImageTk.PhotoImage(image.resize((22, 18), Image.Resampling.LANCZOS), master=root)


class ScrollColumn(ttk.Frame):
    """Scrollable native widgets; wheel events belong to the column under the pointer."""

    def __init__(self, parent, root, background, width):
        super().__init__(parent)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, width=width, height=100, background=background,
                                borderwidth=0, highlightthickness=0, yscrollincrement=12)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        bar.grid(row=0, column=1, sticky="ns")
        def reflect_scroll(first, last):
            bar.set(first, last)
            if float(first) <= 0 and float(last) >= 1:
                bar.grid_remove()
            else:
                bar.grid()
        self.canvas.configure(yscrollcommand=reflect_scroll)
        self.body = tk.Frame(self.canvas, background=background, borderwidth=0)
        item = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(item, width=e.width))
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind(event, self.wheel, add="+")

    def wheel(self, event):
        widget = self.winfo_containing(event.x_root, event.y_root)
        if not widget or not (widget == self or str(widget).startswith(str(self) + ".")):
            return
        if event.num in (4, 5):
            steps = -3 if event.num == 4 else 3
        else:
            delta = event.delta
            steps = -int(delta / 120) if abs(delta) >= 120 else -int(delta)
        if steps and self.canvas.yview() != (0., 1.):
            self.canvas.yview_scroll(steps, "units")
        return "break"


class Workspace:
    def __init__(self, root):
        self.root = root
        configure_styles(root)
        root.title("Neuro Image Viewer")
        root.geometry("1220x760")
        root.minsize(760, 520)
        self.results = Queue()
        self.folders = {}
        self.closed_folders = set()
        self.active = 0
        self.comparing = False
        self.mode = tk.StringVar(value="View")
        self.visibility_icons = {state: visibility_icon(root, state) for state in (False, True)}
        self.channel_buttons = {}
        self.swatches = {}
        self.record_buttons = {}
        self.notice = tk.StringVar(value="")

        self.split = tk.PanedWindow(root, orient="horizontal", sashwidth=4, bg="#b2b2b2",
                                    borderwidth=0, opaqueresize=True)
        self.split.pack(fill="both", expand=True)
        self.library = ttk.Frame(self.split, style="Rail.TFrame")
        self.area = ttk.Frame(self.split)
        self.library_width = 236
        self.library_open = True
        self.library_animation = None
        self.split.add(self.library, width=self.library_width, minsize=150, stretch="never")
        self.split.add(self.area, minsize=500, stretch="always")

        rail_header = ttk.Frame(self.library, style="Rail.TFrame", padding=(8, 8))
        rail_header.pack(fill="x")
        ttk.Label(rail_header, text="Library", style="Rail.TLabel", font="TkHeadingFont",
                  padding=(8, 0)).pack(side="left")
        ttk.Button(rail_header, text="‹", width=3, style="Rail.TButton",
                   command=self.toggle_library, takefocus=True).pack(side="right")
        ttk.Button(self.library, text="＋  Add folder…", command=self.choose_folder,
                   style="Rail.TButton").pack(fill="x", padx=8, pady=(0, 6))
        self.scroller = ScrollColumn(self.library, root, RAIL, 210)
        self.scroller.pack(fill="both", expand=True)
        self.channel_block = ttk.Frame(self.scroller.body, style="Rail.TFrame", padding=(10, 6))
        self.channel_block.pack(fill="x")
        self.record_block = ttk.Frame(self.scroller.body, style="Rail.TFrame", padding=(10, 6))
        self.record_block.pack(fill="x")

        toolbar = ttk.Frame(self.area, padding=(10, 6))
        toolbar.pack(fill="x")
        self.reopen = ttk.Button(toolbar, text="☰  Library", command=self.toggle_library)
        self.mode_bar = ttk.Frame(toolbar)
        self.mode_bar.pack(side="left")
        for label in ("View", "Edit"):
            ttk.Radiobutton(self.mode_bar, text=label, value=label, variable=self.mode,
                            style="Mode.Toolbutton", command=self.layout).pack(side="left")
        self.compare = ttk.Menubutton(toolbar, text="Compare recordings")
        self.compare_menu = tk.Menu(self.compare, tearoff=False, postcommand=self.populate_compare)
        self.compare.configure(menu=self.compare_menu)
        self.compare.pack(side="right", padx=(6, 0))
        self.export = ttk.Menubutton(toolbar, text="Export overlay")
        export_menu = tk.Menu(self.export, tearoff=False)
        for label, suffix in (("Save PNG…", ".png"), ("Save settings…", ".json")):
            export_menu.add_command(label=label, command=lambda s=suffix: self.viewer.save(s))
        self.export.configure(menu=export_menu)
        self.export.pack(side="right")

        self.stage = ttk.Frame(self.area)
        self.stage.pack(fill="both", expand=True)
        self.stage.rowconfigure(0, weight=1)
        self.stage.columnconfigure(0, weight=1, uniform="recording")
        self.inspector = ScrollColumn(self.stage, root, PAPER, 315)
        self.inspector.body.columnconfigure(0, weight=1)
        self.panels, self.viewers = [], []
        for index in range(2):
            panel = ttk.Frame(self.stage)
            viewer = Viewer(root, panel=panel, controls=self.inspector.body)
            viewer.canvas.bind("<Button-1>", lambda event, i=index: self.focus(i))
            viewer.title.bind("<Button-1>", lambda event, i=index: self.focus(i))
            self.panels.append(panel)
            self.viewers.append(viewer)
        root.update_idletasks()
        self.inspector.canvas.configure(width=max(v.side.winfo_reqwidth() for v in self.viewers))
        self.footer = ttk.Label(self.area, textvariable=self.notice, padding=(12, 3), foreground=MUTED)
        self.footer.pack(fill="x")
        self.layout()
        self.rebuild_records()
        root.bind("<Command-o>" if root.tk.call("tk", "windowingsystem") == "aqua" else "<Control-o>",
                  lambda event: self.choose_folder())
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(60, self.poll)

    @property
    def viewer(self):
        return self.viewers[self.active]

    def layout(self):
        editing = self.mode.get() == "Edit"
        self.export.configure(text="Export channel" if editing else "Export overlay")
        for i, viewer in enumerate(self.viewers):
            viewer.set_editing(editing and i == self.active)
            if i == self.active or (self.comparing and not editing):
                col = i if self.comparing and not editing else 0
                self.panels[i].grid(row=0, column=col, sticky="nsew")
            else:
                self.panels[i].grid_remove()
            if viewer.editing:
                viewer.side.grid()
            else:
                viewer.side.grid_remove()
            viewer.schedule_draw()
        if editing:
            self.inspector.grid(row=0, column=2, sticky="ns")
        else:
            self.inspector.grid_remove()
        second = self.comparing and not editing
        self.stage.columnconfigure(1, weight=int(second), uniform="recording" if second else "")
        self.rebuild_channels()

    def focus(self, index):
        if self.active != index:
            self.active = index
            self.layout()
            self.rebuild_records()

    def toggle_library(self):
        if self.library_animation is not None:
            self.root.after_cancel(self.library_animation)
            self.library_animation = None
        moving = [viewer for viewer in self.viewers if viewer.capture_preview_position()]
        if self.library_open:
            self.library_width = self.library.winfo_width()
            self.split.forget(self.library)
            self.reopen.pack(side="left", before=self.mode_bar, padx=(0, 8))
        else:
            self.split.add(self.library, before=self.area, width=self.library_width,
                           minsize=150, stretch="never")
            self.reopen.pack_forget()
        self.library_open = not self.library_open
        self.split.update_idletasks()
        if not moving:
            return
        started = monotonic()

        def settle():
            progress = min(1., (monotonic() - started) / 0.22)
            eased = progress * progress * (3 - 2 * progress)
            for viewer in moving:
                viewer.advance_preview(eased)
            self.library_animation = self.root.after(16, settle) if progress < 1 else None

        settle()

    def choose_folder(self, compare=False):
        folder = filedialog.askdirectory(parent=self.root, mustexist=True)
        if folder:
            self.add_folder(Path(folder), compare)

    def add_folder(self, folder, compare=False):
        folder = folder.resolve()
        self.notice.set(f"Reading {folder.name}…")
        def scan():
            try:
                self.results.put((folder, discover(folder), None, compare))
            except (OSError, ValueError) as error:
                self.results.put((folder, [], str(error), compare))
        Thread(target=scan, daemon=True).start()

    def poll(self):
        try:
            while True:
                folder, recordings, error, compare = self.results.get_nowait()
                if error or not recordings:
                    self.notice.set(error or f"No TIFFs found in {folder.name}.")
                    continue
                self.folders[folder] = recordings
                self.closed_folders.discard(folder)
                if compare and self.viewer.recording:
                    self.compare_with(recordings[0])
                else:
                    self.open_recording(recordings[0])
                    self.notice.set("")
                self.rebuild_records()
        except Empty:
            pass
        for name, swatch in self.swatches.items():
            style = self.viewer.layer_styles.get(name)
            if style and swatch.cget("foreground") != style[0]["color"]:
                swatch.configure(foreground=style[0]["color"])
        self.export.configure(state="normal" if self.viewer.settings and not self.viewer.busy else "disabled")
        self.root.after(60, self.poll)

    def open_recording(self, recording):
        for i, pane in enumerate(self.viewers):
            if (i == self.active or self.comparing) and pane.recording == recording:
                self.focus(i)
                return
        self.viewer.show_recording(recording, tuple(sorted(recording.channels, key=natural)))
        self.rebuild_channels()
        self.rebuild_records()

    def rebuild_channels(self):
        for widget in self.channel_block.winfo_children():
            widget.destroy()
        self.channel_buttons.clear()
        self.swatches.clear()
        viewer = self.viewer
        rec = viewer.recording
        if rec is None:
            return
        editing = self.mode.get() == "Edit"
        heading = "Edit channel" if editing else "Overlay channels"
        ttk.Label(self.channel_block, text=heading, style="Heading.Rail.TLabel").pack(anchor="w", pady=(0, 5))
        for ch in sorted(rec.channels, key=natural):
            chosen = editing and ch == viewer.current_channel
            prefix = "Chosen" if chosen else "Rail"
            row = ttk.Frame(self.channel_block, style=prefix + ".TFrame")
            row.pack(fill="x", pady=1)
            if not editing:
                eye = ttk.Button(row, style=f"Eye.{prefix}.TButton", command=lambda c=ch: self.toggle_channel(c),
                                 compound="image", takefocus=True)
                eye.pack(side="right")
                self.channel_buttons[ch] = eye
                self.update_eye(ch)
            swatch = ttk.Label(row, text="●", style=prefix + ".TLabel", foreground=MUTED)
            swatch.pack(side="left", padx=(6, 0))
            self.swatches[ch] = swatch
            ttk.Button(row, text=ch, command=lambda c=ch: self.edit_channel(c),
                       style=prefix + ".TButton").pack(side="left", fill="x", expand=True)
        hint = "Select a channel to edit it." if editing else "Click a name to edit. Click an eye to show or hide."
        ttk.Label(self.channel_block, text=hint, wraplength=185, style="Muted.Rail.TLabel").pack(anchor="w", pady=5)

    def update_eye(self, ch):
        visible = ch in self.viewer.visible_channels
        action = "Hide" if visible else "Show"
        self.channel_buttons[ch].configure(image=self.visibility_icons[visible], text=f"{action} {ch}")

    def toggle_channel(self, ch):
        pane = self.viewer
        if ch in pane.visible_channels:
            pane.visible_channels.remove(ch)
        else:
            pane.visible_channels.add(ch)
        self.update_eye(ch)
        # An unpaired or damaged channel can prevent the complete recording from
        # loading. Retry the requested subset without manufacturing a paired frame.
        if pane.visible_channels and ((pane.frame is None and not pane.busy)
                                      or not pane.visible_channels.issubset(pane.loaded_channels)):
            channels = tuple(sorted(pane.visible_channels, key=natural))
            pane.reload_channels(channels)
            self.rebuild_channels()
        else:
            pane.schedule_draw()

    def edit_channel(self, ch):
        pane = self.viewer
        self.mode.set("Edit")
        if ch not in pane.loaded_channels or (pane.frame is None and not pane.busy):
            pane.reload_channels((ch,))
        elif pane.frame is None:
            pane.current_channel = ch
            pane.channel.set(ch)
        else:
            pane.activate_layer(ch)
        self.layout()

    def rebuild_records(self):
        for widget in self.record_block.winfo_children():
            widget.destroy()
        self.record_buttons.clear()
        ttk.Label(self.record_block, text="Recordings", style="Heading.Rail.TLabel").pack(anchor="w", pady=(0, 5))
        if not self.folders:
            ttk.Label(self.record_block, text="Add a folder to browse recordings.", wraplength=180,
                      style="Muted.Rail.TLabel").pack(anchor="w")
        for folder, recordings in self.folders.items():
            collapsed = folder in self.closed_folders
            ttk.Button(self.record_block, text=("▸  " if collapsed else "▾  ") + folder.name,
                       style="Rail.TButton", command=lambda f=folder: self.toggle_folder(f)).pack(fill="x")
            if not collapsed:
                for rec in recordings:
                    label = self.record_label(folder, rec)
                    selected = self.viewer.recording == rec
                    button = ttk.Button(self.record_block, text=label, command=lambda r=rec: self.open_recording(r),
                                        style="Chosen.TButton" if selected else "Rail.TButton")
                    button.pack(fill="x", padx=(8, 0), pady=1)
                    self.record_buttons[(rec.folder, rec.name)] = button

    @staticmethod
    def record_label(folder, rec):
        if rec.folder != folder and rec.folder.is_relative_to(folder) and not rec.name.startswith(rec.folder.name):
            return str(rec.folder.relative_to(folder) / rec.name)
        return rec.name

    def toggle_folder(self, folder):
        if folder in self.closed_folders:
            self.closed_folders.remove(folder)
        else:
            self.closed_folders.add(folder)
        self.rebuild_records()

    def populate_compare(self):
        self.compare_menu.delete(0, "end")
        if self.comparing:
            self.compare_menu.add_command(label="End comparison", command=self.end_comparison)
            self.compare_menu.add_separator()
        count = 0
        for folder, recordings in self.folders.items():
            for rec in recordings:
                if rec != self.viewer.recording:
                    self.compare_menu.add_command(label=self.record_label(folder, rec),
                                                  command=lambda r=rec: self.compare_with(r))
                    count += 1
        if count:
            self.compare_menu.add_separator()
        self.compare_menu.add_command(label="Add another folder…", command=lambda: self.choose_folder(compare=True))

    def compare_with(self, rec):
        other = self.viewers[1 - self.active]
        if other.recording != rec or other.requests is None:
            other.show_recording(rec, tuple(sorted(rec.channels, key=natural)))
        self.comparing = True
        self.mode.set("View")
        self.layout()
        self.notice.set("Click a recording to select its channels or export its overlay.")

    def end_comparison(self):
        self.viewers[1 - self.active].stop_reader()
        self.comparing = False
        self.notice.set("")
        self.layout()

    def show_file(self, path):
        path = path.resolve()
        rec = Recording(path.parent, path.name, {"Image": [(0, path)]})
        self.folders.setdefault(path.parent, []).append(rec)
        self.open_recording(rec)

    def close(self):
        if self.library_animation is not None:
            self.root.after_cancel(self.library_animation)
        for viewer in self.viewers:
            viewer.stop_reader()
        self.root.destroy()
