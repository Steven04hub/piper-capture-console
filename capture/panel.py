"""Capture controls hosted by the existing PiPER Tk console."""
import io
import os
import json
import queue
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from time import perf_counter as monotonic
from tkinter import filedialog
from tkinter import ttk

from PIL import Image, ImageTk
from piper_controls import GRIP_FORCE_LEVELS_N
from .cameras import Cameras
from .session import CONFIG, Session, export_dataset
from .jog import start_reason
from .original_xyz import XYZ_FINE_SPEED_M_S, XYZ_LINEAR_SPEED_M_S
from .pad import windows_xinput

BG, CARD, TEXT, MUTED, GREEN, RED = "#101820", "#19252f", "#eff5f5", "#acbec9", "#77e1c0", "#ffa7a5"
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "piper_raw_joint_dual"
FONT = "Microsoft YaHei UI" if os.name == "nt" else "Noto Sans CJK SC"


class CapturePanel:
    def __init__(self, owner):
        self.owner, self.worker = owner, owner.worker
        self.window = tk.Toplevel(owner.root, bg=BG)
        self.window.title("PiPER · 示教采集")
        self.window.geometry("930x660")
        self.window.minsize(840, 610)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.closing = self.closed = self.exporting = self.pad_active = False
        self.replay_view = self.replay_job = None
        self.tasks = queue.SimpleQueue()
        self.cameras = Cameras(CONFIG["cameras"])
        self.worker.collecting.set()
        self.session = Session(self.worker.observations, self.cameras, DEFAULT_ROOT)
        self.session.recover_pending()
        self.task = tk.StringVar(value="Insert the plug into the socket.")
        self.correction = tk.BooleanVar(value=False)
        self.message = tk.StringVar(value="")
        self.pad_message = tk.StringVar()
        self.pad_status = tk.StringVar()
        self.device_label = "正在检测 XInput" if os.name == "nt" else ""
        self.end_device_probe = threading.Event()
        if os.name == "nt":
            threading.Thread(target=self.monitor_xinput, daemon=True).start()
        self.pad_mode = tk.StringVar(value="末端 XYZ")
        self.root_name = tk.StringVar(value=str(self.session.root))
        self.progress = tk.StringVar()
        self.views = {}
        main = tk.Frame(self.window, bg=BG, padx=20, pady=14)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        def title(parent, text, size=15, **opts):
            return tk.Label(parent, text=text, font=(FONT, -size),
                            fg=TEXT, bg=parent["bg"], anchor="w", **opts)
        header = tk.Frame(main, bg=BG)
        header.grid(row=0,column=0,sticky="w")
        title(header, "示教采集", 24).pack(side="left")
        self.takeover = self.button(header, "接管 CAN 控制",
                                    lambda: self.owner.takeover_clicked(parent=self.window))
        self.takeover.pack(side="left", padx=14)
        title(main, "20 Hz   ·   双 RGB   ·   六轴 + 夹爪", 14).grid(row=0,column=1,sticky="e")
        for col, (name, caption) in enumerate((("front","腕部视角  ·  Dabai DC1"),("astra","外部视角  ·  Astra Pro"))):
            card = tk.Frame(main, bg=CARD, padx=7, pady=5)
            card.grid(row=1,column=col,sticky="nsew",padx=(0,6) if col==0 else (6,0),pady=8)
            title(card, caption).pack(fill="x")
            picture = tk.Label(card,bg="#101820",fg=MUTED,text="正在打开相机")
            picture.pack(fill="both",expand=True)
            self.views[name] = picture
        main.rowconfigure(1,weight=1)
        fields=tk.Frame(main,bg=BG)
        fields.grid(row=2,column=0,columnspan=2,sticky="ew",pady=4)
        fields.columnconfigure(1,weight=1)
        title(fields,"任务").grid(row=0,column=0,padx=(0,10))
        tk.Entry(fields,textvariable=self.task,bg=CARD,fg=TEXT,insertbackground=TEXT,
                 relief="flat",font=(FONT,-15)).grid(row=0,column=1,sticky="ew",ipady=4)
        title(fields,"保存到").grid(row=1,column=0,padx=(0,10))
        title(fields,"",13,textvariable=self.root_name).grid(row=1,column=1,sticky="w")
        self.browse = self.button(fields,"选择目录",self.choose_root)
        self.browse.grid(row=1,column=2)
        bar=tk.Frame(main,bg=BG)
        bar.grid(row=3,column=0,columnspan=2,sticky="ew",pady=6)
        self.record=self.button(bar,"开始录制",self.toggle_record,True)
        self.record.pack(side="left",padx=3)
        self.labels=[]
        for name,outcome in (("成功","success"),("失败","failure"),("暂不标注","unknown")):
            b=self.button(bar,name,lambda o=outcome:self.label(o))
            b.pack(side="left",padx=3)
            self.labels.append(b)
        self.correct=tk.Checkbutton(bar,text="标记人工纠错段",variable=self.correction,
                   command=lambda:self.session.mark(self.correction.get()),bg=BG,fg=TEXT,
                   selectcolor=CARD,activebackground=BG,activeforeground=TEXT)
        self.correct.pack(side="left",padx=10)
        self.export=self.button(bar,"导出 LeRobot",self.export_data)
        self.export.pack(side="right")
        self.button(bar,"轨迹优化与回放",self.open_replay).pack(side="right",padx=4)
        controls=tk.Frame(main,bg=CARD,padx=10,pady=6)
        controls.grid(row=4,column=0,columnspan=2,sticky="ew")
        self.pad=self.button(controls,"启用遥操作",self.toggle_pad)
        self.pad.pack(side="left")
        self.prepare=self.button(controls,"5% 移到工作位",lambda:self.owner.action(
            "pad_prepare" if self.pad_mode.get()=="关节" else "pad_prepare_xyz"))
        self.prepare.pack(side="left",padx=4)
        self.mode=ttk.Combobox(controls,state="readonly",values=("关节","末端 XYZ","XYZ 保持朝向"),
                               textvariable=self.pad_mode,width=9)
        self.mode.pack(side="left",padx=5)
        self.estop=self.button(controls,"电子急停",owner.stop)
        self.estop.configure(fg=RED)
        self.estop.pack(side="right")
        title(controls,"",13,textvariable=self.pad_status,wraplength=290).pack(side="left",padx=8)
        self.pad_help = tk.StringVar()
        title(main,"",13,textvariable=self.pad_help,wraplength=790).grid(row=5,column=0,columnspan=2,sticky="w",pady=(5,0))
        grip_row = tk.Frame(main, bg=BG)
        grip_row.grid(row=6, column=0, columnspan=2, sticky="w", pady=(2, 0))
        title(grip_row, "闭爪设定值", 13).pack(side="left")
        self.grip_force = ttk.Combobox(grip_row, state="readonly", width=5,
                                      values=[f"{n:.2f}" for n in GRIP_FORCE_LEVELS_N])
        self.grip_force.set(f"{self.worker.next_grip_force_n:.2f}")
        self.grip_force.pack(side="left", padx=(5, 8))
        self.grip_force.bind("<<ComboboxSelected>>", self.select_grip_force)
        title(grip_row, "LT 一键闭爪，B/RT 张爪。XYZ 档长按 A 回工作位，关节档 A 一键闭爪。X 录制，Y 标成功，Back 标失败，Start 急停。", 13).pack(side="left")
        title(main,"",14,textvariable=self.progress).grid(row=7,column=0,columnspan=2,sticky="w",pady=(6,0))
        title(main,"",13,textvariable=self.message,wraplength=840).grid(row=8,column=0,columnspan=2,sticky="w")
        if self.session.pending:
            self.message.set(f"{self.session.pending.name} 等待标注")
        self.refresh()

    def button(self,parent,text,fn,accent=False):
        return tk.Button(parent,text=text,command=fn,relief="flat",bd=0,padx=13,pady=5,
                         bg=GREEN if accent else "#304350",fg="#102124" if accent else TEXT,
                         font=(FONT,-14),cursor="hand2")

    def choose_root(self):
        if self.session.active or self.session.pending or self.exporting or self.replay_job: return
        name=filedialog.askdirectory(parent=self.window,title="原始示教数据目录")
        if name:
            self.session.root=Path(name)
            self.root_name.set(name)
            self.session.recover_pending()
            if self.replay_view:
                self.replay_view.close()

    def open_replay(self):
        if self.replay_view:
            self.replay_view.window.deiconify()
            self.replay_view.window.lift()
            return
        from .replay_panel import ReplayPanel
        self.replay_view = ReplayPanel(self)

    def toggle_record(self):
        if self.closing or self.exporting or self.replay_job: return
        if self.session.active:
            self.session.stop.set()
        else:
            try:
                self.correction.set(False)
                self.session.start(self.task.get())
                self.message.set("")
            except Exception as exc:
                self.message.set(str(exc))

    def label(self,outcome):
        try:
            old=self.session.pending
            self.session.label(outcome)
            self.message.set(f"{old.name} 已保存标注")
        except Exception as exc:
            self.message.set(str(exc))

    def select_grip_force(self, _event):
        self.worker.next_grip_force_n = float(self.grip_force.get())

    def monitor_xinput(self):
        # Device presence only. This thread has no CAN access or Tk calls.
        read = None
        while not self.end_device_probe.is_set():
            try:
                if read is None:
                    read = windows_xinput()
                sample = read() if read else None
                if sample is None:
                    read = None
                self.device_label = f"{sample['name']} 已连接" if sample else "未检测到 XInput 手柄"
            except OSError:
                read = None
                self.device_label = "XInput 读取失败"
            self.end_device_probe.wait(1)

    def toggle_pad(self):
        if self.pad_active:
            self.worker.pad_exit.set()
        elif self.worker.submit({"关节":"pad","末端 XYZ":"pad_xyz","XYZ 保持朝向":"pad_xyz_hold"}[self.pad_mode.get()]):
            self.pad_active=True
            self.pad_message.set("正在检测手柄")
        else:
            self.message.set("机械臂正在执行其他指令")

    def pad_key(self,key):
        if self.closing: return
        if key=="record": self.toggle_record()
        elif key in ("success","failure") and self.session.pending: self.label(key)

    def export_data(self):
        if self.exporting or self.session.active or self.session.pending or self.replay_job: return
        root=self.session.root
        try:
            count=sum(1 for path in root.glob("episode_*/manifest.json")
                      if (m:=json.loads(path.read_text(encoding="utf-8"))).get("status")=="complete" and m.get("task_outcome")=="success")
            if count < 2: raise ValueError(f"已标成功 {count} 条；导出训练与验证集需要至少 2 条")
        except Exception as exc:
            self.message.set(str(exc))
            return
        dest=root.parent/"exports"/datetime.now().strftime("piper_%Y%m%d_%H%M%S_%f")
        self.exporting=True
        self.message.set("正在导出 LeRobot 数据集…")
        def do_export():
            try:
                export_dataset(root,dest)
                msg=f"已导出到 {dest}"
            except Exception as exc:
                msg=f"导出失败：{exc}"
            self.tasks.put(msg)
        threading.Thread(target=do_export,daemon=False).start()

    def refresh(self):
        if self.closing: return
        while not self.tasks.empty():
            self.message.set(self.tasks.get())
            self.exporting=False
        while not self.session.result.empty():
            self.message.set(self.session.result.get())
        good=True
        for name,view in self.views.items():
            try:
                stamp,data=self.cameras.views[name].current()
                if getattr(view,"stamp",None)!=stamp:
                    with Image.open(io.BytesIO(data)) as img:
                        img.thumbnail((375,245))
                        picture=ImageTk.PhotoImage(img)
                    view.configure(image=picture,text="")
                    view.picture,view.stamp=picture,stamp
            except Exception as exc:
                good=False
                view.configure(image="",text=str(exc),wraplength=340)
        try:
            observation=self.worker.observations.get_observation()
            aperture=f"夹爪 {observation['state'][-1]*1000:.1f} mm"
            force_n = observation["gripper_force_n"]
            if force_n is not None:
                aperture += f" · 力度反馈 {force_n:.2f} N"
        except RuntimeError:
            good=False
            aperture="等待六轴和夹爪反馈"
        session=self.session
        active=session.active
        pending=session.pending
        job=self.replay_job
        if job and not self.worker.occupied.locked():
            self.replay_job=None
        if self.replay_view:
            self.replay_view.refresh()
        self.record.configure(text="结束录制" if active else "开始录制",
                              state="normal" if not job and (active or (good and not pending and not self.exporting
                                                            and not self.owner.takeover_pending)) else "disabled")
        self.correct.configure(state="normal" if active and not job else "disabled")
        for b in self.labels: b.configure(state="normal" if pending and not active and not job else "disabled")
        self.export.configure(state="disabled" if active or pending or self.exporting or job else "normal")
        self.browse.configure(state="disabled" if active or pending or self.exporting or job else "normal")
        status=f"录制中  ·  {session.count} 帧" if active else (f"{pending.name} 待标注" if pending else "待录制")
        reading=self.worker.reading
        online=reading is not None and monotonic()-reading.stamp < .45
        ready=online and reading.ready and not self.worker.occupied.locked()
        takeover_blocker = self.owner.takeover_blocker()
        self.takeover.configure(text="查看接管条件" if takeover_blocker else "接管 CAN 控制", state="normal")
        cartesian = self.pad_mode.get() != "关节"
        reason = start_reason(reading.joints, cartesian) if online and not self.pad_active else ""
        controls = (f"Windows 本地 XYZ。左杆前推 +X、左推 +Y，右杆前升后降。XYZ 平移满杆目标普通 {1000*XYZ_LINEAR_SPEED_M_S:g}、"
                    f"精细 {1000*XYZ_FINE_SPEED_M_S:g} mm/s。方向键和右杆左右调朝向。" if cartesian else
                    "左杆左右 J1、前后 J2，右杆前后 J3、左右 J6，方向键左右 J4、上下 J5。")
        self.pad_help.set("按住 LB 操作，RB 精细。"+controls)
        self.prepare.configure(state="normal" if ready and not active else "disabled")
        work_hint = "工作位会移动整臂（J2 约 80°）" if cartesian else "工作位会移动整臂（J2 约 90°）"
        hint = " · ".join(filter(None, (reason, work_hint))) if not self.pad_active else ""
        if online and not reading.ready and not self.pad_active:
            hint = takeover_blocker or "满足接管条件，可点「接管 CAN 控制」"
        self.progress.set("     ".join(filter(None, (status, aperture, hint))))
        if self.pad_active and not self.worker.occupied.locked(): self.pad_active=False
        self.mode.configure(state="disabled" if self.pad_active else "readonly")
        control_label = "遥操作已启用" if self.pad_active else "遥操作未启用"
        self.pad_status.set(" · ".join(filter(None, (self.device_label, control_label))))
        if self.pad_active and self.pad_message.get():
            self.pad_help.set(self.pad_message.get() + "。 " + self.pad_help.get())
        self.pad.configure(text="停用遥操作" if self.pad_active else "启用遥操作",
                           state="normal" if self.pad_active or (ready and not reason) else "disabled")
        self.window.after(110,self.refresh)

    def close(self):
        if self.closing: return
        self.closing=True
        if self.replay_job:
            self.replay_job.cancel.set()
        if self.replay_view:
            self.replay_view.close()
        self.end_device_probe.set()
        self.session.stop.set()
        if self.pad_active: self.worker.pad_exit.set()
        self.window.withdraw()
        def cleanup():
            if self.replay_job:
                # The worker may still be starting or finalizing the recorder.
                self.worker.occupied.acquire()
                self.worker.occupied.release()
            if self.session.thread: self.session.thread.join()
            self.cameras.close()
        t=threading.Thread(target=cleanup)
        t.start()
        def finish():
            if t.is_alive() or ((self.pad_active or self.replay_job) and self.worker.occupied.locked()):
                self.window.after(60,finish)
                return
            self.worker.collecting.clear()
            self.closed=True
            self.window.destroy()
        finish()
