"""Linked output-based landmark and fluorescence review for registration trials."""

import csv
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
from PIL import Image, ImageTk
from neuro_processor.catalog import PageCache

from .evaluation import measure_window, transient_metrics


ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError)
COLORS = ("#363636", "#287da8", "#bd652b", "#51825b", "#98599f")


class ExternalDialog(simpledialog.Dialog):
    def __init__(self, parent, first):
        self.first = first
        super().__init__(parent, title="Map external TIFF to this channel")

    def body(self, frame):
        ttk.Label(frame, text="Use a single-channel movie with the same pixel size and orientation as the raw channel.",
                  wraplength=470).grid(row=0, columnspan=3, sticky="w")
        self.fields = {}
        for i, (label, value) in enumerate([("First acquisition frame", self.first), ("Crop origin X (px)", 0),
                                            ("Crop origin Y (px)", 0)], 1):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w")
            var = tk.StringVar(value=str(value))
            self.fields[label] = var
            ttk.Entry(frame, textvariable=var, width=12).grid(row=i, column=1, sticky="w")
        self.files = []
        for i, (label, pattern) in enumerate([("Frame map CSV (optional)", "*.csv"),
                                              ("Valid pixel mask TIFF (optional)", "*.tif*")], 4):
            var = tk.StringVar()
            self.files.append(var)
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky="w")
            ttk.Entry(frame, textvariable=var, width=30).grid(row=i, column=1)
            def choose(v=var, p=pattern):
                path = filedialog.askopenfilename(parent=self, filetypes=[("Data", p), ("All files", "*")])
                if path:
                    v.set(path)
            ttk.Button(frame, text="Choose…", command=choose).grid(row=i, column=2)
        ttk.Label(frame, wraplength=455, text="Without a frame map, pages are consecutive. Finite pixels count as valid. "
                  "Supply a valid mask for padded borders or encode invalid samples as NaN.").grid(row=6, columnspan=3)

    def validate(self):
        try:
            first, x, y = [int(v.get()) for v in self.fields.values()]
            frame_map, mask = [v.get().strip() or None for v in self.files]
            self.result = (first, (y,x), mask, frame_map)
            return True
        except ValueError:
            messagebox.showerror("TIFF mapping", "Use integer frame and crop coordinates.", parent=self)
            return False


class ReviewWindow(tk.Toplevel):
    def __init__(self, parent, comparisons):
        super().__init__(parent)
        self.title("Evaluate motion correction")
        self.geometry("1050x740")
        self.comparisons = comparisons
        self.cache = PageCache()
        self.channel = tk.StringVar(self, value=next(iter(comparisons)))
        self.frame = tk.StringVar(self)
        self.landmark = tk.StringVar(self, value="L1")
        self.zoom = tk.StringVar(self, value="1")
        self.masked = tk.BooleanVar(self, value=True)
        self.status = tk.StringVar(self)
        self.center = None
        self.dim = 304
        self.photos = []
        self.trace_window = None
        body = ttk.Frame(self, padding=10)
        body.pack(fill="both", expand=True)
        bar = ttk.Frame(body)
        bar.pack(fill="x")
        ttk.Label(bar, text="Channel").pack(side="left")
        channels = ttk.Combobox(bar, state="readonly", width=10, textvariable=self.channel, values=tuple(comparisons))
        channels.pack(side="left", padx=4)
        channels.bind("<<ComboboxSelected>>", self.change_channel)
        for label, fn in [("Add external TIFF…", self.external), ("Save review…", self.save), ("Load marks…", self.load)]:
            ttk.Button(bar, text=label, command=fn).pack(side="left", padx=2)
        nav = ttk.Frame(body)
        nav.pack(fill="x", pady=5)
        ttk.Label(nav, text="Acquisition frame").pack(side="left")
        field = ttk.Entry(nav, textvariable=self.frame, width=8)
        field.pack(side="left")
        field.bind("<Return>", self.jump)
        for label, fn in [("Go", self.jump), ("‹", lambda: self.step(-1)), ("›", lambda: self.step(1)),
                          ("Go to anchor", self.goto_anchor), ("Set anchor here", self.set_anchor)]:
            ttk.Button(nav, text=label, command=fn).pack(side="left", padx=1)
        ttk.Label(nav, text="Zoom").pack(side="left", padx=(8,2))
        z = ttk.Combobox(nav, textvariable=self.zoom, values=("1","2","4","8"), state="readonly", width=3)
        z.pack(side="left")
        z.bind("<<ComboboxSelected>>", self.render)
        ttk.Checkbutton(nav, text="Show common support", variable=self.masked, command=self.render).pack(side="left")
        self.slider = ttk.Scale(body, from_=0, to=1, command=self.slide)
        self.slider.pack(fill="x")
        strip = ttk.Frame(body)
        strip.pack(fill="x")
        viewport = tk.Canvas(strip, height=self.dim+65, highlightthickness=0)
        scroll = ttk.Scrollbar(strip, orient="horizontal", command=viewport.xview)
        viewport.configure(xscrollcommand=scroll.set)
        viewport.pack(fill="x")
        scroll.pack(fill="x")
        self.panels = ttk.Frame(viewport)
        viewport.create_window((0,0), window=self.panels, anchor="nw")
        self.panels.bind("<Configure>", lambda e: viewport.configure(scrollregion=viewport.bbox("all")))
        marks = ttk.Frame(body)
        marks.pack(fill="x", pady=4)
        ttk.Label(marks, text="Landmark").pack(side="left")
        self.names = ttk.Combobox(marks, textvariable=self.landmark, width=12)
        self.names.pack(side="left", padx=3)
        self.names.bind("<<ComboboxSelected>>", self.render)
        self.names.bind("<Return>", self.render)
        ttk.Label(marks, text="Click the same feature in each panel at the anchor and later frames. Shift-click to center zoom.").pack(side="left")
        self.table = ttk.Treeview(body, columns=("movie","frames","samples","missing","px","um"), show="headings", height=4)
        for key, title, width in [("movie","Movie",170),("frames","Matched / supplied frames",155),
                                  ("samples","Paired / attempted observations",180),("missing","Marked missing¹",105),
                                  ("px","Median / P95 (px)",120),("um","Median / P95 (µm)",120)]:
            self.table.heading(key,text=title)
            self.table.column(key,width=width,minwidth=40)
        self.table.pack(fill="both",expand=True)
        ttk.Label(body, text="¹ On non-anchor frames. Missing or unmarked points exclude that landmark/frame from every method’s paired score.").pack(anchor="w")
        foot = ttk.Frame(body)
        foot.pack(fill="x", pady=4)
        ttk.Button(foot, text="Measure fluorescence & QC…", command=self.trace).pack(side="left")
        ttk.Label(foot,textvariable=self.status, wraplength=750).pack(side="left",padx=8)
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.change_channel()

    @property
    def model(self):
        return self.comparisons[self.channel.get()]

    def destroy(self):
        self.cache.close()
        super().destroy()

    def change_channel(self, *_):
        self.center = None
        # Keep simultaneous channels at the same acquisition time when both contain it.
        try:
            self.index = self.model.ids.index(int(self.frame.get()))
        except ValueError:
            self.index = self.model.ids.index(self.model.anchor)
        self.slider.configure(to=max(1, len(self.model.ids)-1))
        self.slider.set(self.index)
        for w in self.panels.winfo_children():
            w.destroy()
        self.canvases = []
        self.captions = []
        for j, movie in enumerate(self.model.movies):
            col = ttk.Frame(self.panels, padding=(0,0,6,0))
            col.pack(side="left")
            ttk.Label(col,text=movie.label).pack(anchor="w")
            canvas = tk.Canvas(col,width=self.dim,height=self.dim,bg="#1e1e1e",highlightthickness=0)
            canvas.pack()
            canvas.bind("<Button-1>",lambda e,n=j: self.click(e,n))
            canvas.bind("<Shift-Button-1>",lambda e,n=j: self.click(e,n,center=True))
            caption = ttk.Label(col)
            caption.pack(side="left")
            ttk.Button(col,text="Missing",command=lambda n=j:self.mark(n,None)).pack(side="right")
            self.canvases.append(canvas)
            self.captions.append(caption)
        self.refresh_anchor()

    def refresh_anchor(self):
        try:
            self.anchors, self.anchor_mask = self.model.read(self.cache,self.model.anchor)
            finite = self.anchors[0][np.isfinite(self.anchors[0])]
            self.levels = np.percentile(finite,[1,99.8]) if finite.size else (0,1)
            self.render()
        except ERRORS as exc:
            self.planes = []
            for canvas in self.canvases:
                canvas.delete("all")
            self.status.set(str(exc))

    def slide(self, value):
        idx = min(len(self.model.ids)-1, round(float(value)))
        if idx != self.index:
            self.index = idx
            self.render()

    def step(self, offset):
        self.slider.set(max(0,min(len(self.model.ids)-1,self.index+offset)))
        self.slide(self.slider.get())

    def goto_anchor(self):
        self.frame.set(str(self.model.anchor))
        self.jump()

    def jump(self, *_):
        try:
            idx = self.model.ids.index(int(self.frame.get()))
        except ValueError:
            self.status.set("Choose an acquisition frame shared by the selected movies.")
            return
        self.slider.set(idx)
        self.slide(idx)

    def set_anchor(self):
        i = self.model.ids[self.index]
        if i == self.model.anchor:
            return
        if self.model.points and not messagebox.askyesno("Change anchor", "Clear this channel’s landmark marks and use this frame as the anchor?",parent=self):
            return
        self.model.points.clear()
        self.model.anchor = i
        self.refresh_anchor()

    def render(self, *_):
        i = self.model.ids[self.index]
        self.frame.set(str(i))
        try:
            self.planes, self.common = self.model.read(self.cache,i)
        except ERRORS as exc:
            self.planes = []
            for c in self.canvases:
                c.delete("all")
            self.status.set(str(exc))
            return
        h,w = self.model.shape
        factor = int(self.zoom.get())
        width,height = max(1, round(w/factor)), max(1, round(h/factor))
        cx,cy = self.center or ((w-1)/2,(h-1)/2)
        x0,y0 = int(np.clip(round(cx-(width-1)/2),0,w-width)),int(np.clip(round(cy-(height-1)/2),0,h-height))
        scale = self.dim/max(width,height)
        dw,dh = max(1,round(width*scale)),max(1,round(height*scale))
        left,top=(self.dim-dw)//2,(self.dim-dh)//2
        self.geometry_map=(x0,y0,width,height,left,top,dw,dh)
        self.photos=[]
        low,high = self.levels
        region=np.s_[y0:y0+height,x0:x0+width]
        for n,(canvas,arr,movie) in enumerate(zip(self.canvases,self.planes,self.model.movies)):
            clip=arr[region]
            gray=np.uint8(255*np.clip((np.nan_to_num(clip,nan=low)-low)/max(high-low,1e-8),0,1))
            rgb=np.repeat(gray[:,:,None],3,axis=2)
            if self.masked.get():
                rgb[~self.common[region]]=(63,48,67)
            rgb[~np.isfinite(clip)]=(107,65,80)
            image=Image.fromarray(rgb).resize((dw,dh),Image.Resampling.NEAREST)
            photo=ImageTk.PhotoImage(image,master=self)
            self.photos.append(photo)
            canvas.delete("all")
            canvas.create_image(left,top,image=photo,anchor="nw")
            for (name,frame,key),xy in self.model.points.items():
                if frame==i and key==movie.key and xy is not None:
                    x,y=xy
                    u=left+(x+.5-x0)*dw/width
                    v=top+(y+.5-y0)*dh/height
                    color="#ffee60" if name==self.landmark.get().strip() else "#59dbea"
                    canvas.create_oval(u-3,v-3,u+3,v+3,outline=color)
                    canvas.create_text(u+4,v,anchor="w",text=name,fill=color)
            self.captions[n].configure(text=f"Valid {np.isfinite(arr).mean():.1%}")
        self.status.set(f"{self.model.channel} · anchor {self.model.anchor} · frame {i} · common grid support {self.common.mean():.1%}")
        self.scores()

    def click(self, event, n, center=False):
        if not self.planes:
            return
        x0,y0,w,h,left,top,dw,dh=self.geometry_map
        if not (left<=event.x<left+dw and top<=event.y<top+dh):
            return
        x=float(np.clip(x0+(event.x-left+.5)*w/dw-.5,x0,x0+w-1))
        y=float(np.clip(y0+(event.y-top+.5)*h/dh-.5,y0,y0+h-1))
        if center:
            self.center=(x,y)
            self.render()
        elif self.common[round(y),round(x)]:
            self.mark(n,(x,y))
        else:
            self.status.set("Outside common valid pixels. Mark the feature missing if it cannot be scored.")
        return "break"

    def mark(self,n,xy):
        name=self.landmark.get().strip()
        if not name or not self.planes:
            self.status.set("Enter a landmark name and select an available frame.")
            return
        m=self.model
        m.points[name,m.ids[self.index],m.movies[n].key]=xy
        self.render()

    def scores(self):
        def pair(values):
            return " / ".join(f"{v:.2f}" for v in values) if values[0] is not None else "—"
        self.table.delete(*self.table.get_children())
        rows,_=self.model.summarize()
        for r in rows:
            self.table.insert("","end",values=(r["label"],f"{len(self.model.ids)} / {r['total_frames']}",
                f"{r['paired']} / {r['attempted']}",r["marked_missing"],pair(r["median_p95_px"]),pair(r["median_p95_um"])))
        self.names.configure(values=sorted({k[0] for k in self.model.points}))

    def external(self):
        path=filedialog.askopenfilename(parent=self,title=f"Corrected TIFF for {self.model.channel}",filetypes=[("TIFF","*.tif*"),("All files","*")])
        if path:
            spec=ExternalDialog(self,self.model.ids[0]).result
            if spec:
                try:
                    self.model.add_external(self.cache,path,*spec)
                    self.change_channel()
                except ERRORS as exc:
                    messagebox.showerror("External TIFF",str(exc),parent=self)

    def save(self):
        path=filedialog.asksaveasfilename(parent=self,defaultextension=".json",initialfile=f"{self.model.channel}_landmarks.json")
        if path:
            try:
                Path(path).write_text(json.dumps(self.model.report(),indent=2,allow_nan=False),encoding="utf-8")
            except ERRORS as exc:
                messagebox.showerror("Save review",str(exc),parent=self)

    def load(self):
        path=filedialog.askopenfilename(parent=self,filetypes=[("Landmark review","*.json")])
        if path:
            try:
                self.model.restore(json.loads(Path(path).read_text(encoding="utf-8")),self.cache)
                self.frame.set(str(self.model.anchor))
                self.change_channel()
            except ERRORS as exc:
                messagebox.showerror("Load marks",str(exc),parent=self)

    def trace(self):
        if self.trace_window and self.trace_window.winfo_exists():
            self.trace_window.destroy()
        self.trace_window = WindowMetrics(self,self.model,self.landmark.get().strip(),self.index)


class WindowMetrics(tk.Toplevel):
    """Incremental calculation keeps long reviews cancellable by closing the window."""

    def __init__(self, parent, model, name, index):
        super().__init__(parent)
        self.title("Matched-frame fluorescence and coverage")
        self.transient(parent)
        self.grab_set()
        self.model = model
        self.cache = PageCache()
        self.job = None
        self.pending = None
        self.rows = []
        self.first = tk.StringVar(self, value=str(model.ids[index]))
        self.last = tk.StringVar(self, value=str(model.ids[min(index+199,len(model.ids)-1)]))
        self.radius = tk.StringVar(self, value="3")
        self.status = tk.StringVar(self)
        self.trace_name = tk.StringVar(self, value=name if all(
            model.points.get((name, model.anchor, m.key)) is not None for m in model.movies) else "")
        controls = ttk.Frame(self,padding=8)
        controls.pack(fill="x")
        for text,var,width in [("First frame",self.first,7),("Last frame",self.last,7),("Landmark (blank = QC)",self.trace_name,10),
                               ("Radius (px)",self.radius,4)]:
            ttk.Label(controls,text=text).pack(side="left",padx=2)
            ttk.Entry(controls,textvariable=var,width=width).pack(side="left")
        self.run = ttk.Button(controls,text="Measure",command=self.calculate)
        self.run.pack(side="left",padx=4)
        self.export = ttk.Button(controls,text="Export CSV…",command=self.save,state="disabled")
        self.export.pack(side="left")
        event_controls = ttk.Frame(self, padding=(8, 2))
        event_controls.pack(fill="x")
        self.baseline = tk.StringVar(self)
        self.polarity = tk.StringVar(self, value="positive")
        ttk.Label(event_controls, text="Single transient (optional) · Last baseline frame").pack(side="left")
        ttk.Entry(event_controls, textvariable=self.baseline, width=8).pack(side="left", padx=4)
        ttk.Combobox(event_controls, textvariable=self.polarity, values=("positive", "negative"),
                     state="readonly", width=8).pack(side="left")
        self.chart = tk.Canvas(self,width=740,height=210,bg="#fafafa",highlightthickness=0)
        self.chart.pack(padx=8,pady=4)
        self.summary = ttk.Treeview(self, columns=("name","coverage","corr","n","roi","peak","width"), show="headings", height=5)
        for key,label in [("name","Movie"),("coverage","Retained area"),("corr","5th percentile r"),
                          ("n","Scored / matched"),("roi","ROI pixels"),("peak","Peak ΔF / frame"),("width","FWHM frames")]:
            self.summary.heading(key,text=label)
            self.summary.column(key,width=145 if key=="name" else 105)
        self.summary.pack(fill="x",padx=8)
        ttk.Label(self,textvariable=self.status,wraplength=730).pack(anchor="w",padx=8,pady=6)
        self.status.set("Choose a matched acquisition range. A landmark marked in every anchor panel enables a fixed-ROI fluorescence trace.")
        self.protocol("WM_DELETE_WINDOW",self.destroy)

    def destroy(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
            self.pending = None
        if self.job is not None:
            self.job.close()
        self.cache.close()
        super().destroy()

    def calculate(self):
        try:
            first,last,radius = int(self.first.get()),int(self.last.get()),int(self.radius.get())
            if not 0 <= radius <= max(self.model.shape) or radius > 100:
                raise ValueError("Use a measurement radius from 0 to 100 pixels within the image dimensions.")
            self.ids = [i for i in self.model.ids if first <= i <= last]
            if not self.ids:
                raise ValueError("No common acquisition frames in that interval.")
            name = self.trace_name.get().strip()
            if name and any(self.model.points.get((name,self.model.anchor,m.key)) is None for m in self.model.movies):
                raise ValueError("Mark the named landmark in every anchor panel, or leave its name blank for QC only.")
        except ERRORS as exc:
            self.status.set(str(exc))
            return
        try:
            self.baseline_value = int(self.baseline.get()) if self.baseline.get().strip() else None
            if self.baseline_value is not None and (not name or not self.ids[0] <= self.baseline_value < self.ids[-1]):
                raise ValueError("For a transient, choose a marked landmark and a baseline ending before the response.")
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.event_polarity = self.polarity.get()
        self.rows.clear()
        self.chart.delete("all")
        self.summary.delete(*self.summary.get_children())
        self.run.state(["disabled"])
        self.export.state(["disabled"])
        self.job = measure_window(self.model,self.cache,self.ids,name or None,radius)
        self.completed = 0
        self.advance()

    def advance(self):
        import time
        self.pending = None
        deadline = time.monotonic()+.035
        try:
            while time.monotonic()<deadline:
                chunk = next(self.job)
                if chunk:
                    self.rows.extend(chunk)
                self.completed += 1
        except StopIteration:
            self.job = None
            self.run.state(["!disabled"])
            self.export.state(["!disabled"])
            self.show_results()
            return
        except ERRORS as exc:
            self.job = None
            self.run.state(["!disabled"])
            self.status.set(str(exc))
            return
        self.status.set(f"Reading frame data · {self.completed} / {2*len(self.ids)}")
        self.pending = self.after(1,self.advance)

    def show_results(self):
        by_movie = [self.rows[j::len(self.model.movies)] for j in range(len(self.model.movies))]
        traces = []
        for movie, rows in zip(self.model.movies, by_movie):
            rs = [r["correlation_to_anchor"] for r in rows if r["correlation_to_anchor"] is not None]
            p05 = f"{np.percentile(rs,5):.3f}" if rs else "—"
            peak, width = "—", "—"
            if self.baseline_value is not None:
                metrics = transient_metrics(rows, self.baseline_value, self.event_polarity)
                if metrics["peak_frame"] is not None:
                    peak = f"{metrics['peak_change_f']:.3g} / {metrics['peak_frame']}"
                if metrics["width_frames"] is not None:
                    width = f"{metrics['width_frames']:.2f}"
                for row in rows:
                    row.update(metrics)
            self.summary.insert("","end",values=(movie.label,f"{rows[0]['retained_fraction']:.1%}",p05,
                                f"{len(rs)} / {len(rows)}",rows[0]["roi_pixels"] if rows[0]["landmark"] else "—", peak, width))
            if rows[0]["mean_fluorescence"] is not None:
                traces.append([r["mean_fluorescence"] for r in rows])
        if traces:
            low,high = np.min(traces),np.max(traces)
            self.chart.create_text(4,8,anchor="nw",text=f"Mean fluorescence (source units)    {low:.3g} – {high:.3g}")
            for j,values in enumerate(traces):
                color = COLORS[j % len(COLORS)]
                frame_ids = np.asarray(self.ids)
                x = 34 + 675 * (frame_ids-frame_ids[0]) / max(1, frame_ids[-1]-frame_ids[0])
                y = 165 - 122 * (np.asarray(values)-low) / max(high-low, 1e-12)
                breaks = np.flatnonzero(np.diff(frame_ids) != 1) + 1
                for segment in np.split(np.column_stack((x,y)), breaks):
                    if len(segment) > 1:
                        self.chart.create_line(*segment.ravel().tolist(), fill=color, width=2)
                    else:
                        xx, yy = segment[0]
                        self.chart.create_oval(xx-1, yy-1, xx+1, yy+1, fill=color, outline="")
                self.chart.create_text(34+j*145,192,text=self.model.movies[j].label[:21],fill=color,anchor="w")
            self.chart.create_text(34,177,anchor="w",text=f"Acquisition frames {self.ids[0]} – {self.ids[-1]}")
        else:
            self.chart.create_text(370,100,text="No fixed-ROI trace. Mark a common landmark at the anchor and check its valid support.")
        self.status.set(f"{len(self.ids)} matched frames · common grid area {self.rows[0]['common_grid_fraction']:.1%} · "
                        "Correlation uses each movie’s anchor on the same fixed pixel mask. CSV includes individual frame values.")

    def save(self):
        path=filedialog.asksaveasfilename(parent=self,defaultextension=".csv",initialfile=f"{self.model.channel}_matched_frames.csv")
        if path:
            try:
                with Path(path).open("w",newline="",encoding="utf-8") as stream:
                    writer=csv.DictWriter(stream,fieldnames=self.rows[0])
                    writer.writeheader()
                    writer.writerows(self.rows)
            except OSError as exc:
                messagebox.showerror("Export measurements",str(exc),parent=self)
