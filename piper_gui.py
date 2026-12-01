"""PiPER desktop console."""
from contextlib import contextmanager
import sys
import logging
import os
import queue
import subprocess
import tkinter as tk
from datetime import datetime
from logging.handlers import RotatingFileHandler
from math import degrees, radians
from pathlib import Path
from time import perf_counter as monotonic
from tkinter import messagebox, ttk

from piper_controls import Controller, takeover_pose_blocker
from piper_transport import LINK_NAME

BG, CARD, TILE = "#101820", "#19252f", "#21313d"
TEXT, MUTED, LINE = "#eff5f5", "#acbec9", "#354954"
ACCENT, INK, ALERT = "#77e1c0", "#103126", "#ffa7a5"
FONT, MONO = ("Microsoft YaHei UI", "Consolas") if os.name == "nt" else ("Noto Sans CJK SC", "DejaVu Sans Mono")


def label(parent, text, size=14, color=TEXT, bold=False, mono=False, **kw):
    return tk.Label(parent, text=text, fg=color, bg=parent.cget("bg"), bd=0,
                    font=(MONO if mono else FONT, -size, "bold" if bold else "normal"), **kw)


def button(parent, text, command, kind="normal"):
    palette = {"normal": (TILE, TEXT), "primary": (ACCENT, INK), "stop": ("#572e35", ALERT)}
    bg, fg = palette[kind]
    return tk.Button(parent, text=text, command=command, font=(FONT, -14, "bold"),
                     bg=bg, fg=fg, activebackground=LINE, activeforeground=TEXT,
                     disabledforeground="#81929a", relief="flat", bd=0, padx=11, pady=6,
                     highlightthickness=1, highlightbackground=LINE, highlightcolor=ACCENT,
                     cursor="hand2", takefocus=True)


class Panel:
    def __init__(self, root, worker):
        self.root, self.worker = root, worker
        self.root.title("PiPER 机械臂控制台")
        self.root.configure(bg=BG)
        self.root.geometry("1040x732")
        self.root.minsize(880, 690)
        self.previous_link = None
        self.previous_control_state = None
        self.notice = None
        self.buttons = {}
        self.active = False
        self.quitting = False
        self.capture_panel = None
        self.takeover_pending = False
        self.speed = tk.StringVar(value="30")
        self.step = tk.StringVar(value="5")
        self.pose_cells, self.joints, self.bars = [], [], []
        outer = tk.Frame(root, bg=BG, padx=24, pady=14)
        outer.pack(fill="both", expand=True)
        top = tk.Frame(outer, bg=BG)
        top.pack(fill="x", pady=(0, 13))
        label(top, "PiPER", 34, ACCENT, True).pack(side="left")
        label(top, "机械臂控制台", 22, bold=True).pack(side="left", padx=14)
        button(top,"示教采集",self.open_capture,"primary").pack(side="left",padx=10)
        self.buttons["takeover"] = button(top, "接管 CAN 控制", self.takeover_clicked)
        self.buttons["takeover"].configure(state="disabled")
        self.buttons["takeover"].pack(side="left", padx=2)
        self.link_badge = label(top, "●  连接中", 14, MUTED, True)
        self.link_badge.pack(side="right")
        label(top, f"pyAgxArm  /  {LINK_NAME}", 13, MUTED, mono=True).pack(side="right", padx=18)

        status = tk.Frame(outer, bg=TILE, padx=14, pady=8)
        status.pack(fill="x", pady=(0, 14))
        self.details = []
        for i, name in enumerate(("控制模式", "控制器", "驱动使能", "运动模式")):
            status.columnconfigure(i, weight=1, uniform="stat")
            cell = tk.Frame(status, bg=TILE)
            cell.grid(row=0, column=i, sticky="ew")
            label(cell, name, 12, MUTED).pack(anchor="w")
            value = label(cell, "—", 16, bold=True)
            value.pack(anchor="w")
            self.details.append(value)

        body = tk.Frame(outer, bg=BG)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3, uniform="body")
        body.columnconfigure(1, weight=2, uniform="body")
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=CARD, padx=18, pady=11)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        right = tk.Frame(body, bg=CARD, padx=18, pady=11)
        right.grid(row=0, column=1, sticky="nsew", padx=(7, 0))

        label(left, "末端位姿", 18, bold=True).pack(anchor="w")
        coords = tk.Frame(left, bg=CARD)
        coords.pack(fill="x", pady=(6, 14))
        for i, name in enumerate(("X", "Y", "Z", "RX", "RY", "RZ")):
            coords.columnconfigure(i % 3, weight=1, uniform="coord")
            cell = tk.Frame(coords, bg=TILE, padx=10, pady=4)
            cell.grid(row=i//3, column=i%3, sticky="nsew", padx=(0, 4), pady=2)
            label(cell, f"{name}   {'mm' if i<3 else '°'}", 12, MUTED, mono=True).pack(anchor="w")
            value = label(cell, "—", 22 if i<3 else 17, ACCENT if i<3 else TEXT, mono=True)
            value.pack(anchor="w")
            self.pose_cells.append(value)
        title = tk.Frame(left, bg=CARD)
        title.pack(fill="x")
        label(title, "关节角度", 18, bold=True).pack(side="left")
        label(title, "刻度 ±180°", 12, MUTED).pack(side="right")
        rows = tk.Frame(left, bg=CARD)
        rows.pack(fill="both", expand=True, pady=(4,0))
        rows.columnconfigure(1, weight=1)
        for i in range(6):
            rows.rowconfigure(i, weight=1)
            label(rows, f"J{i+1}", 14, MUTED, True, True).grid(row=i,column=0,sticky="w")
            bar = tk.Canvas(rows, bg=CARD, height=18, width=140, highlightthickness=0)
            bar.grid(row=i,column=1,sticky="ew",padx=12)
            v = label(rows, "—", 16, mono=True, width=9, anchor="e")
            v.grid(row=i,column=2,sticky="e")
            self.bars.append(bar)
            self.joints.append(v)

        label(right, "运动控制", 18, bold=True).pack(anchor="w")
        setting = tk.Frame(right, bg=CARD)
        setting.pack(fill="x", pady=(8, 8))
        for name, var, values in (("速度 %",self.speed,(10,20,30)),("Z 步长 mm",self.step,(2,5,10))):
            label(setting, name, 12, MUTED).pack(side="left",padx=(0,5))
            ttk.Combobox(setting, state="readonly", textvariable=var, values=values, width=3,
                         font=(MONO,-14)).pack(side="left",padx=(0,10))
        grid = tk.Frame(right, bg=CARD)
        grid.pack(fill="x")
        for i in range(2):
            grid.columnconfigure(i,weight=1,uniform="buttons")
        for i, (key, name, kind) in enumerate((
                ("up","Z+  上抬","normal"), ("down","Z−  下降","normal"),
                ("home","六轴回零","primary"), ("demo","MoveJ + MoveL 示范","normal"),
                ("enable","使能六轴","normal"), ("reset","解除急停","normal"))):
            b=button(grid,name,lambda a=key:self.action(a),kind)
            b.grid(row=i//2,column=i%2,sticky="ew",padx=2,pady=3)
            self.buttons[key]=b
        self.estop=button(right,"■   电子急停",self.stop,"stop")
        self.estop.pack(fill="x",padx=2,pady=(7,10))
        self.action_status=label(right,"等待设备",13,ACCENT,anchor="w",wraplength=305)
        self.action_status.pack(fill="x")
        self.recovery_status = label(right, "", 13, MUTED, anchor="w", justify="left", wraplength=305)
        self.recovery_status.pack(fill="x")
        label(right,"操作记录",15,bold=True).pack(anchor="w",pady=(10,3))
        self.history=tk.Text(right,height=4,bg=CARD,fg=MUTED,font=(FONT,-12),
                             bd=0,highlightthickness=0,wrap="word",state="disabled")
        self.history.pack(fill="both",expand=True)
        self.root.protocol("WM_DELETE_WINDOW",self.close)
        root.after(40,self.refresh)

    def log(self, msg):
        self.history.configure(state="normal")
        self.history.insert("end",f"{datetime.now():%H:%M:%S}  {msg}\n")
        if int(self.history.index("end-1c").split(".")[0])>80:
            self.history.delete("1.0","2.0")
        self.history.see("end")
        self.history.configure(state="disabled")

    def open_capture(self):
        if self.capture_panel and not self.capture_panel.closed:
            if not self.capture_panel.closing:
                self.capture_panel.window.deiconify()
                self.capture_panel.window.lift()
            return
        from capture.panel import CapturePanel
        self.capture_panel = CapturePanel(self)

    def takeover_blocker(self):
        r = self.worker.reading
        cap = self.capture_panel
        if r is None or monotonic()-r.stamp >= .45:
            return "等待新的机械臂反馈"
        if self.worker.stop_requested.is_set() or self.quitting:
            return "正在停止控制"
        if self.worker.occupied.locked():
            return "已有控制任务占用机械臂"
        if cap and cap.session.active:
            return "请先结束本段录制"
        if r.takeover_blocker:
            return r.takeover_blocker
        if not self.worker.joint_limits:
            return "等待 SDK 关节限位"
        return takeover_pose_blocker(r, self.worker.joint_limits)

    def takeover_available(self):
        return not self.takeover_blocker()

    def takeover_clicked(self, parent=None):
        reason = self.takeover_blocker()
        if reason:
            messagebox.showinfo("接管条件", reason, parent=parent or self.root)
        else:
            self.action("takeover", parent=parent)

    def action(self, action, parent=None):
        if action == "takeover":
            if not self.takeover_available():
                return
            if not messagebox.askokcancel(
                    "接管 CAN 控制", "请确认腕部示教灯已灭，"
                    "前臂和腕部有固定支撑，手已离开。\n\n"
                    "切换时可能短暂卸力。现在按当前关节位置接管？",
                    parent=parent or self.root, default="cancel"):
                return
            if not self.takeover_available():
                messagebox.showinfo("接管 CAN 控制", "机械臂状态已改变，请查看控制台反馈。", parent=parent or self.root)
                return
        if action == "reset" and not messagebox.askokcancel(
                "控制器复位卸力", "复位会让六轴卸力。请确认前臂和腕部已稳固支撑，手已离开。", parent=self.root):
            return
        if self.worker.submit(action,int(self.speed.get()),int(self.step.get())):
            self.active=True
            if action == "takeover":
                self.takeover_pending = True
                if self.capture_panel and not self.capture_panel.closing:
                    self.capture_panel.message.set("正在接管 CAN 控制")
            self.action_status.config(text="指令处理中",fg=ACCENT)
            for b in self.buttons.values(): b.config(state="disabled")

    def stop(self):
        self.worker.stop_requested.set()
        self.active=True
        self.action_status.config(text="正在请求电子急停",fg=ALERT)

    def close(self):
        if self.quitting: return
        self.quitting=True
        if self.capture_panel and not self.capture_panel.closed:
            self.capture_panel.close()
        self.worker.closing.set()
        self.action_status.config(text="正在关闭连接",fg=MUTED)
        def finish():
            if self.worker.is_alive() or (self.capture_panel and not self.capture_panel.closed):
                self.root.after(80,finish)
            else: self.root.destroy()
        finish()

    def refresh(self):
        if self.quitting: return
        while True:
            try: kind, msg = self.worker.events.get_nowait()
            except queue.Empty: break
            cap=self.capture_panel
            if cap and not cap.closing:
                if self.takeover_pending and kind in ("progress","done","error","stop"):
                    cap.message.set(msg)
                elif kind=="pad_key":
                    cap.pad_key(msg)
                elif kind in ("pad_done","pad_error"):
                    cap.pad_message.set("")
                    cap.message.set(msg)
                elif cap.pad_active and kind in ("progress","stop"):
                    cap.pad_message.set(msg)
            if kind=="pad_key": continue
            if kind in ("done","error","stop"):
                self.takeover_pending = False
            logging.getLogger("piper.console").info("%s %s",kind,msg)
            self.notice=msg
            self.log(self.notice)
            self.action_status.config(text=self.notice,fg=ALERT if kind in ("error","pad_error","stop") else ACCENT)
        r=self.worker.reading
        if r and monotonic()-r.stamp>.45: r=None
        link="实时连接" if r else self.worker.link
        if not r and link=="实时连接": link="等待最新关节读数"
        if link!=self.previous_link:
            self.log(link)
            logging.getLogger("piper.console").info("连接 %s",link)
            self.previous_link=link
            if not self.notice: self.action_status.config(text="就绪" if r and r.ready else link)
        self.link_badge.config(text=f"●  {link}",fg=ACCENT if r else MUTED)
        enabled=sum(bool(v) for v in r.enabled) if r else 0
        values=("—",)*4
        if r:
            teaching = {1:"示教 · 录制中", 2:"示教 · 录制已结束"}.get(r.teach,"示教")
            mode_names={0:"待机",1:"CAN 控制",2:teaching}
            health=("正常" if r.health==0 and not r.err else
                    "急停" if r.health==1 else f"{r.health_name} · {r.err}")
            values=(mode_names.get(r.ctrl,str(r.ctrl)),health,f"{enabled} / 6",r.mode)
        for i,(widget,val) in enumerate(zip(self.details,values)):
            widget.config(text=val,fg=ALERT if i==1 and r and (r.health or r.err) else TEXT)
        for i,widget in enumerate(self.pose_cells):
            v=(r.pose[i]*1000 if i<3 else degrees(r.pose[i])) if r else None
            widget.config(text="—" if v is None else f"{v:.2f}")
        for i,(bar,widget) in enumerate(zip(self.bars,self.joints)):
            v=degrees(r.joints[i]) if r else None
            widget.config(text="—" if v is None else f"{v:.2f}°")
            w=max(bar.winfo_width()-6,4); mid=w/2+3
            bar.delete("all")
            bar.create_line(3,9,w+3,9,fill=LINE,width=3)
            bar.create_line(mid,3,mid,15,fill=MUTED)
            if v is not None:
                x=mid+max(-180,min(180,v))*w/360
                bar.create_line(mid,9,x,9,fill=ACCENT,width=3)
                bar.create_oval(x-3,6,x+3,12,fill=ACCENT,outline="")
        busy=self.worker.occupied.locked() or self.worker.stop_requested.is_set()
        blocker = self.takeover_blocker()
        hint = ""
        if r and not r.ready:
            if r.ctrl == 1 and r.can_enable and not busy:
                hint = "等待六轴使能"
            else:
                hint = f"接管条件：{blocker}" if blocker else (
                    "六轴已卸力，可按当前位置接管" if r.unloaded_recovery else "可接管 CAN 控制")
        self.recovery_status.configure(text=hint)
        state = ((r.ctrl, r.health, r.err, r.teach, r.motion, tuple(r.enabled), blocker)
                 if r else None)
        if state != self.previous_control_state:
            if r:
                logging.getLogger("piper.console").info(
                    "控制状态 ctrl=%d health=%d err=0x%04X teach=%d motion=%d enabled=%s 接管=%s",
                    r.ctrl, r.health, r.err, r.teach, r.motion, "".join(str(int(v)) for v in r.enabled),
                    blocker or "可用")
            self.previous_control_state = state
        for key,b in self.buttons.items():
            permitted=bool(r and r.ready)
            if key=="demo": permitted=permitted and max(abs(v) for v in r.joints)<=radians(1)
            if key=="reset": permitted=bool(r and r.health==1)
            if key=="enable": permitted=bool(r and r.can_enable and not r.ready)
            if key=="takeover":
                b.configure(text="查看接管条件" if blocker else "接管 CAN 控制",
                            state="normal")
                continue
            b.configure(state="normal" if permitted and not busy else "disabled")
        self.estop.config(state="normal" if r or self.worker.occupied.locked() else "disabled")
        self.root.after(120,self.refresh)


@contextmanager
def single_instance():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.CreateMutexW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.CreateMutexW(None, False, r"Local\PiPER.Native.Console")
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        acquired = ctypes.get_last_error() != 183
        try:
            yield acquired
        finally:
            kernel.CloseHandle(handle)
        return
    import fcntl
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    with (runtime / "piper-console.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def main():
    root = tk.Tk(className="PiperControl")
    root.withdraw()
    with single_instance() as acquired:
        if not acquired:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                ui = ctypes.WinDLL("user32")
                ui.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
                ui.FindWindowW.restype = wintypes.HWND
                ui.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
                ui.SetForegroundWindow.argtypes = [wintypes.HWND]
                hwnd = ui.FindWindowW(None, "PiPER · 示教采集") or ui.FindWindowW(None, "PiPER 机械臂控制台")
                if hwnd:
                    ui.ShowWindow(hwnd, 9)
                    ui.SetForegroundWindow(hwnd)
            else:
                subprocess.run(["wmctrl", "-a", "PiPER 机械臂控制台"], check=False)
            root.destroy()
            return
        log_dir = (Path(os.environ["LOCALAPPDATA"]) / "PiPER" / "logs" if os.name == "nt" else
                   Path(os.environ.get("XDG_STATE_HOME") or Path.home()/".local/state") / "piper")
        try:
            log_dir.mkdir(parents=True,exist_ok=True)
            handler=RotatingFileHandler(log_dir/"controls.log",maxBytes=250_000,backupCount=1,encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            logger=logging.getLogger("piper.console")
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)
        except OSError as exc:
            logging.warning("无法写入控制台操作日志：%s",exc)
        worker=Controller()
        panel = Panel(root,worker)
        worker.start()
        root.deiconify()
        if "--replay" in sys.argv:
            def open_replay():
                panel.open_capture()
                panel.capture_panel.open_replay()
            root.after_idle(open_replay)
        elif "--capture" in sys.argv:
            root.after_idle(panel.open_capture)
        try: root.mainloop()
        finally:
            worker.closing.set()
            worker.join(timeout=3)


if __name__=="__main__":
    main()
