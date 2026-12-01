"""Source video, joint-plan preview and real replay in the desktop console."""
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from pathlib import Path
from time import perf_counter
from tkinter import filedialog, ttk

import numpy as np
from PIL import Image, ImageTk

from .export import image_path
from .panel import BG, CARD, FONT, GREEN, MUTED, RED, TEXT
from .replay import Replay, Schedule, start_difference, prepare, preparation_key
from .gripper_reviews import load_review, save_review
from .arm_model import ArmGeometry
from .trajectory import Options, Plan, jaw_positions


SMOOTH = {"轻  0.08 s": .08, "标准  0.15 s": .15, "强  0.25 s": .25}
GRIPS = {"跟随原开度": "width", "确认抓放事件 · 设定力": "grasp"}
CAMERAS = (("front", "腕部相机"), ("astra", "外部相机"))


def show_image(view, path, row, camera, size):
    try:
        with Image.open(image_path(path, row["images"][camera])) as img:
            img.thumbnail(size)
            picture = ImageTk.PhotoImage(img)
        view.configure(image=picture, text="")
        view.picture = picture
    except (OSError, KeyError, ValueError) as exc:
        view.configure(image="", text=str(exc), wraplength=250)


class RecordingViewer:
    """Play disk frames on their recorded monotonic timeline, with measured state."""
    def __init__(self, parent, path):
        self.path = path
        self.rows = [json.loads(line) for line in (path/"frames.jsonl").read_bytes().splitlines()]
        self.times = np.array([r["captured_monotonic"] for r in self.rows])
        self.times -= self.times[0]
        self.window = tk.Toplevel(parent, bg=BG)
        self.window.title(f"实拍回看 · {path.name}")
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.images = {}
        for i, (name, caption) in enumerate(CAMERAS):
            tk.Label(self.window, text=caption, bg=BG, fg=TEXT).grid(row=0,column=i)
            img = tk.Label(self.window, bg=CARD, fg=TEXT)
            img.grid(row=1,column=i,padx=4)
            self.images[name] = img
        self.t = tk.DoubleVar(value=0.)
        self.start = self.timer = None
        self.info = tk.StringVar()
        slider = ttk.Scale(self.window, from_=0., to=self.times[-1], variable=self.t,
                           command=self.seek)
        slider.grid(row=2,column=0,columnspan=2,sticky="ew",padx=10,pady=7)
        self.button = ttk.Button(self.window,text="播放实拍",command=self.play)
        self.button.grid(row=3,column=0,columnspan=2)
        tk.Label(self.window, textvariable=self.info, bg=BG, fg=TEXT, font=(FONT,-13)).grid(
            row=4,column=0,columnspan=2,pady=5)
        self.last = None
        self.draw()

    def draw(self):
        i = max(0, int(np.searchsorted(self.times, self.t.get(), side="right")-1))
        if i == self.last:
            return
        self.last = i
        row = self.rows[i]
        for key, view in self.images.items():
            show_image(view, self.path, row, key, (400,300))
        q = np.asarray(row["state"])
        cmd = row.get("replay_command")
        error = (f"   ·   与最近关节指令最大差 {np.max(np.abs(q[:6]-cmd['joints_deg'])):.2f}°"
                 if cmd and "joints_deg" in cmd else "")
        self.info.set(f"{self.times[i]:.2f} / {self.times[-1]:.2f} s   ·   第 {i+1} 帧   ·   "
                      f"实测 {np.array2string(q[:6], precision=1)}°   ·   夹爪 {q[6]*1000:.1f} mm{error}")

    def seek(self, _):
        if self.timer is not None:
            self.window.after_cancel(self.timer)
            self.timer = None
        self.start = None
        self.button.configure(text="播放实拍")
        self.draw()

    def play(self):
        if self.start is not None:
            self.seek(None)
            return
        at = self.t.get() if self.t.get() < self.times[-1]-.001 else 0.
        self.start = perf_counter()-at
        self.button.configure(text="暂停实拍")
        self.tick(self.start)

    def tick(self, start):
        self.timer = None
        if self.start != start:
            return
        at = min(self.times[-1], perf_counter()-start)
        self.t.set(at)
        self.draw()
        if at < self.times[-1]:
            self.timer = self.window.after(20, self.tick, start)
        else:
            self.seek(None)

    def close(self):
        if self.timer is not None:
            self.window.after_cancel(self.timer)
        self.window.destroy()


class ReplayPanel:
    def __init__(self, capture):
        self.capture = capture
        self.window = tk.Toplevel(capture.window, bg=BG)
        self.window.title("PiPER · 轨迹优化与回放")
        width = max(820, min(980, self.window.winfo_screenwidth()-40))
        height = max(650, min(755, self.window.winfo_screenheight()-85))
        self.window.geometry(f"{width}x{height}")
        self.window.minsize(820, 650)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.plan = self.last_job = self.play_start = None
        self.play_timer = None
        self.sources = {}
        self.generation = 0
        self.results = queue.SimpleQueue()
        self.schedule_results = queue.SimpleQueue()
        self.schedule_cache = {}
        self.prepared_cache = {}
        self.preflight_errors = {}
        self.preparation_executor = ThreadPoolExecutor(max_workers=1)
        self.preview_geometry = self.execution_geometry = None
        self.schedule_request = 0
        self.confirmed_grips = None
        self.confirmed_plan = None
        self._width_grips_cache = None
        self.protect = None
        self.image_index = None
        self.last_recorded = self.viewer = None
        self.live = False
        self.projections = []
        self.source = tk.StringVar()
        self.smooth = tk.StringVar(value="标准  0.15 s")
        self.strengths = dict(SMOOTH)
        self.shorten = tk.BooleanVar(value=True)
        self.grip = tk.StringVar(value=next(iter(GRIPS)))
        self.rate = tk.StringVar(value="1.0")
        self.position = tk.DoubleVar(value=0.)
        self.metrics = tk.StringVar()
        self.time_label = tk.StringVar()
        self.status = tk.StringVar()
        self.device = tk.StringVar()
        self.contact_text = tk.StringVar(value="保留抓放时序；人工纠错及指定保留段保持原动作")
        self.force_text = tk.StringVar()

        main = tk.Frame(self.window, bg=BG, padx=16, pady=10)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(3, weight=1)
        def row(i):
            f = tk.Frame(main, bg=BG)
            f.grid(row=i, column=0, sticky="ew", pady=2)
            return f
        def label(parent, text="", var=None, color=TEXT, size=13):
            w = tk.Label(parent, text=text, textvariable=var, bg=BG, fg=color,
                         font=(FONT, -size), anchor="w")
            w.pack(side="left", padx=(0, 6))
            return w
        def combo(parent, var, values, width, change=None, **kw):
            cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=width, **kw)
            cb.pack(side="left", padx=(0, 9))
            if change:
                cb.bind("<<ComboboxSelected>>", lambda _: change())
            return cb
        def button(parent, text, fn, accent=False):
            b = capture.button(parent, text, fn, accent)
            b.pack(side="left", padx=(0, 6))
            return b

        bar = row(0)
        label(bar, "原始示范", size=16)
        self.source_box = combo(bar, self.source, (), 35, self.select_source, postcommand=self.list_sources)
        self.open_button = button(bar, "打开已存方案", self.open_saved)
        self.generate_button = button(bar, "重新生成", self.generate)
        self.review_button = button(bar, "回看实拍", self.review)
        opt = row(1)
        label(opt, "关节平滑")
        self.smooth_box = combo(opt, self.smooth, list(SMOOTH), 15, self.generate)
        self.idle_check = tk.Checkbutton(opt, text="缩短长停顿", variable=self.shorten, command=self.generate,
                                         bg=BG, fg=TEXT, selectcolor=CARD, activebackground=BG,
                                         activeforeground=TEXT, font=(FONT, -13))
        self.idle_check.pack(side="left", padx=6)
        self.protect_button = button(opt, "从当前画面保留原动作", self.protect_here)
        self.clear_button = button(opt, "取消保留段", self.clear_protection)
        label(row(2), var=self.metrics, color=GREEN)
        self.graph = tk.Canvas(main, bg=CARD, height=145, highlightthickness=0)
        self.graph.grid(row=3, column=0, sticky="nsew")
        self.graph.bind("<Configure>", lambda _: self.draw_paths())
        images = row(4)
        images.columnconfigure((0, 1), weight=1)
        self.views, self.captions = {}, {}
        for col, (key, caption) in enumerate(CAMERAS):
            self.captions[key] = tk.Label(images, text="原录制 · "+caption, bg=BG, fg=MUTED, font=(FONT,-12))
            self.captions[key].grid(row=0, column=col)
            view = tk.Label(images, bg=CARD, fg=MUTED)
            view.grid(row=1, column=col)
            self.views[key] = view
        timeline = row(5)
        self.play_button = button(timeline, "播放预览", self.play)
        self.slider = ttk.Scale(timeline, from_=0., to=1., variable=self.position,
                                command=self.scrub)
        self.slider.pack(side="left", fill="x", expand=True, padx=6)
        label(timeline, var=self.time_label)
        label(row(6), var=self.contact_text, color=MUTED)
        motion = row(7)
        label(motion, "回放倍率")
        self.rate_box = combo(motion, self.rate, ("0.5", "0.75", "1.0"), 6, self.show_metrics)
        self.grip_box = combo(motion, self.grip, list(GRIPS), 23, self.grip_changed)
        self.edit_grips_button = button(motion, "查看／编辑抓放事件", self.edit_grips)
        label(motion, var=self.force_text)
        bar = row(8)
        self.align = button(bar, "5% 对齐起点和开度", lambda: self.run(True))
        self.record = button(bar, "真机回放并重录", lambda: self.run(False), True)
        self.stop = button(bar, "停止回放", self.cancel)
        button(bar, "电子急停", capture.owner.stop).configure(fg=RED)
        label(row(9), var=self.device, color=MUTED)
        self.status_label = tk.Label(main, textvariable=self.status, bg=BG, fg=TEXT, font=(FONT,-14),
                                     wraplength=900, justify="left", anchor="w")
        self.status_label.grid(row=10, column=0, sticky="ew")
        self.list_sources()
        if self.sources:
            success = [s for s in self.sources if "· 成功 ·" in s]
            self.source.set((success or list(self.sources))[-1])
            self.select_source()
        else:
            self.status.set("当前数据目录里还没有完整的实机示范")

    def list_sources(self):
        sources = {}
        for path in sorted(self.capture.session.root.glob("episode_*/manifest.json")):
            try:
                m = json.loads(path.read_text(encoding="utf8"))
                if m.get("status") == "complete" and not m.get("mock"):
                    outcome = {"success":"成功", "failure":"失败"}.get(m.get("task_outcome"), "未标注")
                    name = f"{path.parent.name} · {outcome} · {m['frames']/m['control_hz']:.1f} s"
                    origin = m.get("operator_session", {}).get("replay", {}).get("source_episode")
                    if origin:
                        name += f" · 重录自 {origin.removeprefix('episode_')}"
                    sources[name] = path.parent
            except (OSError, ValueError, KeyError, ZeroDivisionError):
                continue
        self.sources = sources
        self.source_box.configure(values=list(sources))

    def select_source(self):
        self.last_recorded = None
        self.protect = None
        self.position.set(0.)
        src = self.sources.get(self.source.get())
        saved = sorted((src.parent/"replay_plans").glob(f"{src.name}-*.json"),
                       key=lambda path: path.stat().st_mtime_ns) if src else []
        self.generate(saved[-1] if saved else None)

    def protect_here(self):
        if self.plan is not None:
            idx = self.source_index()
            self.protect = float(self.plan.source_t[idx])
            self.generate()

    def clear_protection(self):
        self.protect = None
        self.generate()

    def open_saved(self):
        selected = filedialog.askopenfilename(parent=self.window, title="选择已保存的回放方案",
                                               initialdir=self.capture.session.root/"replay_plans",
                                               filetypes=[("PiPER 回放方案","*.json")])
        if selected:
            self.last_recorded = None
            self.generate(Path(selected))

    def review(self):
        path = self.last_recorded or self.sources.get(self.source.get())
        if path is None:
            return
        try:
            self.pause()
            if self.viewer and self.viewer.window.winfo_exists():
                self.viewer.close()
            self.viewer = RecordingViewer(self.window, path)
        except (OSError, ValueError, KeyError) as exc:
            self.status.set(str(exc))

    def generate(self, saved=None):
        if self.capture.replay_job:
            return
        src = self.sources.get(self.source.get())
        if src is None and saved is None:
            return
        self.pause()
        self.generation += 1
        number = self.generation
        root = self.capture.session.root
        opts = Options(self.strengths[self.smooth.get()], self.shorten.get(), self.protect)
        self.plan = self.image_index = None
        self.metrics.set("")
        self.time_label.set("")
        self.graph.delete("all")
        for view in self.views.values():
            view.configure(image="", text="")
        self.status.set("正在生成方案与原轨迹对照…")
        def build():
            try:
                plan = Plan.reopen(saved, root) if saved else Plan(src, opts)
                if not saved:
                    plan.save()
                self.results.put((number, plan, ""))
            except Exception as exc:
                self.results.put((number, None, str(exc)))
        threading.Thread(target=build, daemon=True).start()

    def loaded(self, plan):
        self.plan = plan
        if self.confirmed_plan != plan.plan_id:
            mode,events = load_review(plan)
            self.confirmed_grips = events
            self.confirmed_plan = plan.plan_id if events is not None else None
            self.grip.set(next(k for k,v in GRIPS.items() if v == mode))
        self.list_sources()
        self.source.set(next((k for k, path in self.sources.items() if path.resolve() == plan.source),
                             plan.source.name))
        strength = next((k for k,v in self.strengths.items() if v == plan.options.smooth_s),
                        f"自定义 {plan.options.smooth_s:g} s")
        self.strengths[strength] = plan.options.smooth_s
        self.smooth_box.configure(values=list(self.strengths))
        self.smooth.set(strength)
        self.shorten.set(plan.options.shorten_pauses)
        self.protect = plan.options.preserve_from_s
        self.contact_text.set(f"原片 {self.protect:.2f} s 起保留原关节采样点和停顿。下发节拍由回放倍率与关节限速决定。"
                              if self.protect is not None else "抓放时序已保留，关节仍参与平滑。人工纠错及手选保留段保持原动作。")
        self.slider.configure(to=float(plan.source_t[-1]))
        self.position.set(min(self.position.get(), float(plan.source_t[-1])))
        self.show_metrics()
        self.draw_paths()
        self.status.set(f"方案已保存 · {plan.path.name}")
        self.update_frame()

    def active_grips(self, plan):
        mode = GRIPS[self.grip.get()]
        if mode == 'grasp':
            return self.confirmed_grips if getattr(self, 'confirmed_plan', None) == plan.plan_id else None
        cached = getattr(self, '_width_grips_cache', None)
        if cached is not None and cached[0] == plan.plan_id:
            return cached[1]
        grips = plan.gripper_commands('width')
        self._width_grips_cache = (plan.plan_id, grips)
        return grips

    def show_metrics(self):
        if self.plan is None:
            return
        self.pause()
        p = self.plan
        speed = float(self.rate.get())
        key = (p.plan_id, speed)
        self.schedule_request += 1
        number = self.schedule_request
        grips = self.active_grips(p)
        cached = self.schedule_cache.get(key)
        self.metrics.set('正在后台计算回放时序与整段路径…')
        def build():
            schedule = cached
            error = ''
            prepared = None
            def current():
                if number != self.schedule_request:
                    raise RuntimeError('预检参数已更新')
            try:
                current()
                if schedule is None:
                    schedule = Schedule(p, speed)
                if self.preview_geometry is None:
                    self.preview_geometry = ArmGeometry()
                    self.execution_geometry = ArmGeometry()
                current()
                # Publish preview/start alignment availability before the long scan.
                self.schedule_results.put((number,key,schedule,None,None))
                if grips is not None:
                    fingerprint = preparation_key(schedule,p,grips)
                    if fingerprint in self.preflight_errors:
                        raise ValueError(self.preflight_errors[fingerprint])
                    prepared = self.prepared_cache.get(fingerprint)
                    if prepared is None:
                        prepared = prepare(schedule,p,grips,self.preview_geometry,self.execution_geometry,
                                           interrupt=current)
            except Exception as exc:
                error = str(exc)
            self.schedule_results.put((number, key, schedule, error, prepared))
        self.preparation_executor.submit(build)

    def render_metrics(self, schedule):
        p = self.plan
        a, b = p.acceleration
        self.metrics.set(f"原始 {p.source_t[-1]:.1f} s   →   优化 {p.t[-1]:.1f} s   ·   "
                         f"预计回放 {schedule.duration:.1f} s   ·   同节点／时轴加速度 RMS {a:.1f} → {b:.1f} °/s²   ·   "
                         f"保留采样点的指尖中心最大偏移 {p.max_deviation_mm:.1f} mm")

    def grip_changed(self):
        if GRIPS[self.grip.get()] == 'grasp':
            if self.plan and self.confirmed_plan == self.plan.plan_id:
                save_review(self.plan,'grasp',self.confirmed_grips)
                self.show_metrics()
            else:
                self.edit_grips()
        else:
            if self.plan:
                save_review(self.plan,'width',self.confirmed_grips)
            self.show_metrics()

    def edit_grips(self):
        p = self.plan
        if p is None or self.capture.replay_job:
            return
        dialog = tk.Toplevel(self.window)
        dialog.title('确认抓放事件（开度反馈无法区分主动张爪与滑动）')
        tk.Label(dialog, text='选择事件后修改时间、动作和目标开度；可删除误判或保留部分闭爪。\n'
                 'close/narrow 使用选定力度；open 使用张爪力度。确认前不会执行。').pack(padx=10,pady=8)
        editor = ttk.Treeview(dialog, columns=('time','kind','width'), show='headings',height=14)
        for column,title in zip(('time','kind','width'),('轨迹时间 (s)','动作','开度 (mm)')):
            editor.heading(column,text=title)
        editor.pack(padx=10)
        events = self.confirmed_grips if self.confirmed_plan == p.plan_id else p.gripper_commands('grasp')
        for t,kind,width in events:
            editor.insert('', 'end', values=(f'{t:.8f}',kind,f'{width*1000:.4f}'))
        fields = [tk.StringVar(value=v) for v in ('0','close','0')]
        form = tk.Frame(dialog); form.pack(pady=6)
        ttk.Entry(form,textvariable=fields[0],width=15).pack(side='left')
        ttk.Combobox(form,textvariable=fields[1],values=('close','open','narrow'),state='readonly',width=10).pack(side='left')
        ttk.Entry(form,textvariable=fields[2],width=15).pack(side='left')
        def selected(_):
            if editor.selection():
                for var,value in zip(fields,editor.item(editor.selection()[0],'values')):
                    var.set(value)
        editor.bind('<<TreeviewSelect>>',selected)
        def update():
            if editor.selection():
                editor.item(editor.selection()[0],values=[v.get() for v in fields])
        ttk.Button(form,text='更新选中行',command=update).pack(side='left')
        ttk.Button(form,text='删除选中行',command=lambda: editor.delete(*editor.selection())).pack(side='left')
        error = tk.StringVar()
        tk.Label(dialog, textvariable=error).pack()
        def cancel():
            self.grip.set(next(iter(GRIPS)))
            save_review(p,'width',self.confirmed_grips if self.confirmed_plan == p.plan_id else None)
            dialog.destroy()
        def accept():
            if self.capture.replay_job:
                error.set('回放正在运行，结束后可更新事件')
                return
            try:
                events = []
                for item in editor.get_children():
                    at,kind,width = editor.item(item,'values')
                    at,width = float(at),float(width)/1000
                    if (not np.isfinite([at,width]).all() or not 0 <= at <= p.t[-1]
                            or not 0 <= width <= .07 or kind not in ('close','open','narrow')
                            or (events and at < events[-1][0])):
                        raise ValueError('事件须按时间排序，时间在轨迹内，目标开度为 0–70 mm')
                    events.append((at,kind,width))
                self.confirmed_plan, self.confirmed_grips = p.plan_id, events
                save_review(p,'grasp',events)
                self.grip.set(next(k for k,v in GRIPS.items() if v == 'grasp'))
                dialog.destroy()
                self.show_metrics()
            except (ValueError, TypeError) as exc:
                error.set(str(exc))
        ttk.Button(dialog, text='确认这些事件', command=accept).pack(side='left',padx=10,pady=10)
        ttk.Button(dialog, text='取消，跟随原开度', command=cancel).pack(side='left')
        dialog.protocol('WM_DELETE_WINDOW', cancel)

    def draw_paths(self):
        g, p = self.graph, self.plan
        g.delete("all")
        self.projections = []
        if p is None:
            return
        w, h = max(20,g.winfo_width()), max(20,g.winfo_height())
        for side, (axis, title) in enumerate(((1,"俯视 X / Y"), (2,"侧视 X / Z"))):
            left = side*w/2
            ref, opt = p.original_xyz[:, [0, axis]], p.xyz[:, [0, axis]]
            points = np.vstack((ref, opt))
            center = (points.max(axis=0)+points.min(axis=0))/2
            scale = min((w/2-32)/max(5, np.ptp(points[:,0])), (h-48)/max(5,np.ptp(points[:,1])))
            transform = np.array([max(.01,scale), -max(.01,scale)])
            offset = np.array([left+w/4, (h+24)/2]) - center*transform
            self.projections.append((axis, transform, offset))
            for line, color, width in ((ref,"#a4b1bf",3), (opt,GREEN,1.4)):
                stride = max(1, len(line)//1200)
                pixels = np.vstack((line[::stride],line[-1]))*transform+offset
                g.create_line(*pixels.ravel().tolist(), fill=color, width=width)
            g.create_text(left+10, 5, text=title+" · 指尖中心", fill=TEXT, font=(FONT,-12), anchor="nw")
        g.create_text(w-10, 5, text="灰 · 原始     绿 · 优化", fill=GREEN, anchor="ne", font=(FONT,-12))
        self.draw_cursor()

    def source_index(self):
        t = self.plan.source_t
        i = min(len(t)-1, int(np.searchsorted(t, self.position.get())))
        return i-1 if i and self.position.get()-t[i-1] < t[i]-self.position.get() else i

    def draw_cursor(self):
        p = self.plan
        if p is None:
            return
        pos = self.position.get()
        at = float(np.interp(pos, p.source_t[p.indices], p.t))
        self.time_label.set(f"原片 {pos:.2f} s   ·   优化 {at:.2f} s")
        self.graph.delete("cursor")
        raw = p.original_xyz[self.source_index()]
        new = jaw_positions(p.target(at)[0][None, :])[0]
        for axis, transform, offset in self.projections:
            for xyz, color, rad in ((raw,"#dbe2e8",5), (new,GREEN,3)):
                x,y = xyz[[0,axis]]*transform+offset
                self.graph.create_oval(x-rad,y-rad,x+rad,y+rad,outline=color,width=2,tags="cursor")

    def update_frame(self):
        p = self.plan
        if p is None or self.live:
            return
        self.draw_cursor()
        idx = self.source_index()
        if idx == self.image_index:
            return
        self.image_index = idx
        for name, view in self.views.items():
            show_image(view, p.source, p.rows[idx], name, (300,152))

    def scrub(self, _):
        self.pause()
        self.update_frame()

    def pause(self):
        if self.play_timer is not None:
            self.window.after_cancel(self.play_timer)
            self.play_timer = None
        self.play_start = None
        self.play_button.configure(text="播放预览")

    def play(self):
        if self.plan is None:
            return
        if self.play_start is not None:
            self.pause()
            return
        p = self.plan
        at = float(np.interp(self.position.get(), p.source_t[p.indices], p.t))
        if at >= p.t[-1]-.01:
            at = 0.
        self.preview_schedule = self.schedule_cache.get((p.plan_id, float(self.rate.get())))
        if self.preview_schedule is None:
            self.status.set('当前倍率尚无可用时序，可更换倍率或重新生成；方案仍保留。')
            return
        s = self.preview_schedule
        self.preview_wall = np.linspace(0., s.duration, len(s.at))
        self.play_start = perf_counter()-float(np.interp(at, s.at, self.preview_wall))
        self.play_button.configure(text="暂停预览")
        self.play_tick(self.play_start)

    def play_tick(self, started):
        self.play_timer = None
        if self.play_start != started:
            return
        p = self.plan
        at = float(np.interp(perf_counter()-started, self.preview_wall, self.preview_schedule.at))
        self.position.set(float(np.interp(at, p.t, p.source_t[p.indices])))
        self.update_frame()
        if at >= p.t[-1]:
            self.pause()
        else:
            self.play_timer = self.window.after(40, self.play_tick, started)

    def run(self, align):
        p, cap = self.plan, self.capture
        if not p or cap.replay_job:
            return
        self.pause()
        try:
            if cap.exporting or cap.session.active or cap.session.pending:
                raise ValueError("请先完成当前录制、标注或导出")
            if cap.pad_active or cap.worker.occupied.locked():
                raise ValueError("当前运动已占用机械臂，遥操作可在采集页停用")
            reading = cap.worker.reading
            if reading is None or perf_counter()-reading.stamp > .45:
                raise ValueError("等待 PiPER USB-CAN 实时反馈；离线预览可继续使用")
            if not reading.ready:
                raise ValueError("请在控制台接管 CAN 并使能六轴")
            schedule = self.schedule_cache.get((p.plan_id, float(self.rate.get())))
            if schedule is None:
                self.show_metrics()
                self.status.set('正在后台准备此倍率的时序，请等待计算结果。')
                return
            job = Replay(p, cap.session, speed=float(self.rate.get()), grip_mode=GRIPS[self.grip.get()],
                         force_n=cap.worker.next_grip_force_n,
                         confirmed_grips=self.confirmed_grips if self.confirmed_plan == p.plan_id else None,
                         schedule=schedule,execution_geometry=self.execution_geometry)
            fingerprint = preparation_key(schedule,p,job.grips)
            job.prepared = self.prepared_cache.get(fingerprint)
            if not align and job.prepared is None:
                self.status.set(self.preflight_errors.get(fingerprint) or '整段路径后台预检尚未完成')
                return
            if not align:
                reason = start_difference(job, reading.joints, cap.worker.observations.get_observation()["state"][-1])
                if reason:
                    raise ValueError(reason)
                for cam in cap.cameras.views.values():
                    cam.current()
            if not cap.worker.submit("replay_align" if align else "replay", replay=job):
                raise RuntimeError("机械臂正在执行其他指令")
            self.last_job = cap.replay_job = job
            self.status.set(job.progress)
        except Exception as exc:
            self.status.set(str(exc))

    def cancel(self):
        if self.capture.replay_job:
            self.capture.replay_job.cancel.set()
            self.status.set("正在停止回放")

    def store_preparation(self, number, key, schedule, error, prepared):
        if number == self.schedule_request and self.plan and key == (self.plan.plan_id, float(self.rate.get())):
            if schedule is not None:
                self.schedule_cache[key] = schedule
                self.render_metrics(schedule)
                grips = self.active_grips(self.plan)
                if grips is not None:
                    fingerprint = preparation_key(schedule,self.plan,grips)
                    if error:
                        self.prepared_cache.pop(fingerprint,None)
                        self.preflight_errors[fingerprint] = error
                    elif prepared is not None:
                        self.prepared_cache[prepared.key] = prepared
                        self.preflight_errors.pop(prepared.key,None)
            else:
                self.metrics.set('此倍率时间规划失败；可切换倍率，当前方案已保留。')
            self.status.set(error or ('整段路径预检完成' if prepared else '后台预检中；可预览或单独对齐起点'))

    def refresh(self):
        while not self.results.empty():
            number, plan, message = self.results.get()
            if number == self.generation:
                if plan:
                    try:
                        self.loaded(plan)
                    except (OSError, ValueError) as exc:
                        self.status.set(str(exc))
                else:
                    self.status.set(message)
        while not self.schedule_results.empty():
            number,key,schedule,error,prepared = self.schedule_results.get()
            self.store_preparation(number,key,schedule,error,prepared)
        job = self.capture.replay_job
        if self.last_job:
            self.status.set(self.last_job.progress)
            if job:
                self.live = True
                # The capture window already decoded the two live previews.
                for name, caption in CAMERAS:
                    self.captions[name].configure(text="实时 · "+caption)
                    v = self.capture.views[name]
                    self.views[name].configure(image=v.cget("image"), text=v.cget("text"))
                if job.path_time is not None:
                    p = job.plan
                    self.position.set(float(np.interp(job.path_time, p.t, p.source_t[p.indices])))
                    self.draw_cursor()
            if job is None:
                self.capture.message.set(self.last_job.progress)
                if self.last_job.destination and self.last_job.destination == self.capture.session.pending:
                    self.last_recorded = self.last_job.destination
                self.last_job = None
                self.live = False
                self.image_index = None
                for name, caption in CAMERAS:
                    self.captions[name].configure(text="原录制 · "+caption)
                self.update_frame()
        for b in (self.align, self.record, self.protect_button, self.clear_button, self.play_button):
            b.configure(state="normal" if self.plan and not job else "disabled")
        self.edit_grips_button.configure(state='disabled' if job else 'normal')
        p = self.plan
        schedule = self.schedule_cache.get((p.plan_id,float(self.rate.get()))) if p else None
        prepared = None
        if schedule is not None:
            grips = self.active_grips(p)
            if grips is not None:
                prepared = self.prepared_cache.get(preparation_key(schedule,p,grips))
        self.record.configure(state='normal' if prepared and not job else 'disabled')
        self.align.configure(state='normal' if schedule is not None and self.execution_geometry is not None and not job else 'disabled')
        self.stop.configure(state="normal" if job else "disabled")
        self.open_button.configure(state="disabled" if job else "normal")
        self.review_button.configure(text="回看本次重录" if self.last_recorded else "回看实拍",
                                     state="disabled" if job else "normal")
        self.slider.configure(state="disabled" if job else "normal")
        self.generate_button.configure(state="disabled" if job else "normal")
        self.idle_check.configure(state="disabled" if job else "normal")
        for box in (self.source_box, self.smooth_box, self.grip_box, self.rate_box):
            box.configure(state="disabled" if job else "readonly")
        self.force_text.set('开度跟随不保证夹持力' if (job.grip_mode if job else GRIPS[self.grip.get()]) == 'width'
                            else (f"本次闭爪设定 {job.force_n:.2f} N" if job else
                            f"闭爪设定 {self.capture.worker.next_grip_force_n:.2f} N（采集页可调）"))
        r = self.capture.worker.reading
        link = "USB-CAN 在线" if r and perf_counter()-r.stamp < .45 else "等待 USB-CAN"
        p = self.plan
        if p is None:
            self.device.set(link)
        else:
            events = self.confirmed_grips if self.confirmed_plan == p.plan_id else []
            closings = [t for t,k,_ in events if k in ('close','narrow')]
            grip_hint = (" · 已确认闭爪 " + "、".join(f"{t:.1f} s" for t in closings[:6])
                         if closings and GRIPS[self.grip.get()] == "grasp" else "")
            self.device.set(f"{link} · 起点六轴 {np.array2string(p.q[0], precision=1)}° · "
                            f"开度 {p.width[0]*1000:.1f} mm{grip_hint}。请按原位置摆好工件。")

    def close(self):
        self.schedule_request += 1
        self.preparation_executor.shutdown(wait=False,cancel_futures=True)
        self.cancel()
        self.pause()
        if self.viewer and self.viewer.window.winfo_exists():
            self.viewer.close()
        self.capture.replay_view = None
        self.window.destroy()
