"""Read-only Tk dashboard for Snake experiments."""
import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic, time

import psutil

from .progress import OUTPUTS, PASSIVE, STAGES, STALE_AFTER, read_json, read_status

DASH = "—"
UNKNOWN = "未確定"
GIB = 1024**3
GAP = 1000


def phase_dir(outputs, phase):
    name = re.sub(r"^phase\s*", "", phase.strip(), flags=re.IGNORECASE)
    if not re.fullmatch(r"[0-9]+(?:[._-][0-9a-zA-Z]+)*", name):
        raise ValueError("Phase must look like 5.0")
    return outputs / ("phase" + name.replace(".", "_"))


def available(outputs):
    try:
        return sorted(p.parent for p in outputs.glob("*/status.json") if p.is_file())
    except OSError:
        return []


def automatic(outputs):
    try:
        pointer = read_json(outputs / "current.json")
        folder = Path(pointer["output"])
        if folder.is_absolute() and (folder / "status.json").is_file():
            return folder
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        pass
    candidates = []
    for folder in available(outputs):
        try:
            candidates.append(((folder / "status.json").stat().st_mtime_ns, folder))
        except OSError:
            continue
    return max(candidates)[1] if candidates else None


def snapshot(folder, now=None):
    if folder is None:
        return {"stage": "ready", "detail": "実験の開始を待っています"}
    try:
        s = read_status(folder)
    except FileNotFoundError:
        return {"stage": "ready", "detail": "status.json の作成待ち"}
    except (TypeError, ValueError, OSError, OverflowError, RecursionError) as exc:
        return {"stage": "error", "error": f"status.json を読み取れません（{type(exc).__name__}）"}
    if s["stage"] not in PASSIVE:
        age = (time() if now is None else now) - s["updated"]
        reason = ""
        if not -5 <= age <= STALE_AFTER:
            reason = "最終更新から 20 秒超、または時刻が不正です"
        else:
            try:
                if abs(psutil.Process(s["pid"]).create_time() - s["process_started"]) > 0.01:
                    reason = "PID が別のプロセスに変わりました"
            except psutil.AccessDenied:
                pass  # Rely on the time limit when the process cannot be queried.
            except (psutil.Error, ValueError, TypeError, OverflowError):
                reason = "通知元のプロセスが終了しました"
        if reason:
            s.update(stage="stale", detail=f"{reason}（直前は{STAGES[s['stage']]}）", remaining_s=None)
    return s


def directory_bytes(directory):
    total = 0
    for parent, _, names in os.walk(directory):
        for name in names:
            try:
                total += (Path(parent) / name).stat().st_size
            except OSError:
                continue
    return total


def commit_free():
    if os.name != "nt":
        return None

    class PerformanceInfo(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("pages", ctypes.c_size_t * 10),
                    ("counts", ctypes.c_ulong * 3)]

    info = PerformanceInfo()
    if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), ctypes.sizeof(info)):
        return max(0, info.pages[1] - info.pages[0]) * info.pages[9]
    return None


def resources(folder):
    ram = psutil.virtual_memory()
    data = dict(cpu=psutil.cpu_percent(), ram=ram.total - ram.available, free=ram.available,
                commit=commit_free())
    try:
        data["drive"] = shutil.disk_usage(folder if folder.exists() else folder.anchor or ".").free
    except OSError:
        pass
    try:
        raw = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, check=True, timeout=2,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for key, value in zip(("gpu", "temp", "vram", "vfree"), raw.stdout.splitlines()[0].split(b",")):
            if value.strip().isdigit():
                data[key] = int(value)
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return data


def duration(seconds):
    if seconds is None or not 0 <= seconds < 1e11:
        return UNKNOWN
    return str(timedelta(seconds=round(seconds)))


def stamp(value, missing=DASH):
    try:
        return datetime.fromtimestamp(value).strftime("%Y/%m/%d %H:%M:%S") if value else missing
    except (OSError, OverflowError, ValueError, TypeError):
        return missing


def ratio(done, total):
    return min(100.0, 100 * (done or 0) / total) if total else 0.0


def fraction(done, total):
    if done is None and total is None:
        return DASH
    return f"{done or 0:,} / " + (f"{total:,}" if total is not None else UNKNOWN)


def workflow_percent(s):
    if s.get("stage") == "done":
        return 100.0
    total, done = s.get("workflow_total"), s.get("workflow_done")
    if not isinstance(total, (float, int)) or not isinstance(done, (float, int)):
        return None
    return ratio(done, total) if total > 0 and 0 <= done < total else None


def values(s, hardware, size, now=None):
    now = time() if now is None else now
    stage = s["stage"]
    overall = ratio(s.get("transitions"), s.get("total_transitions"))
    current = ratio(s.get("trial_steps"), s.get("trial_total"))
    started = s.get("started")
    end = s.get("ended") or (s.get("updated") if stage == "stale" else now)
    elapsed = max(0, end - started) if started and end else None
    remaining = s.get("remaining_s") if stage not in PASSIVE else None
    eta = s["updated"] + remaining if remaining is not None and remaining > 0 else None
    if eta is not None and eta <= now:
        eta = None

    def field(key):
        v = s.get(key)
        if v is None or v == "":
            return DASH
        return f"{v:,}" if isinstance(v, (int, float)) else str(v)

    def unit(key, suffix, scale=1, precision=0):
        v = hardware.get(key)
        return f"{v/scale:,.{precision}f}{suffix}" if v is not None else DASH

    def gb(key):
        return unit(key, " GiB", GIB, 2)

    speed = s.get("speed")
    rate = f"{speed:,.1f} {s.get('unit', '遷移')}/秒" if speed is not None and stage == "training" else DASH
    trials = fraction(s.get("done_trials"), s.get("total_trials"))
    progress = fraction(s.get("transitions"), s.get("total_transitions"))
    trial = fraction(s.get("trial_steps"), s.get("trial_total"))
    if progress != DASH:
        progress += " " + str(s.get("unit", "遷移"))
    if trial != DASH:
        trial += " " + str(s.get("unit", "遷移"))
    workflow_end = s.get("ended") if stage == "done" else s.get("workflow_eta")
    if stage != "done" and (stage in PASSIVE or not isinstance(workflow_end, (float, int)) or workflow_end <= now):
        workflow_end = None
    workflow_left = 0 if stage == "done" else (workflow_end - now if workflow_end else None)
    rows = {
        "全工程・経過 / 残り": f"{duration(elapsed)} / {duration(workflow_left)}",
        "全工程・完了予定日時": stamp(workflow_end, UNKNOWN),
        "学習方式": field("method"),
        "試行名 / 学習 seed": f"{field('trial')} / {s.get('seed') if s.get('seed') is not None else DASH}",
        "完了試行": trials,
        "全体・実行済み / 予定": progress,
        "現試行・実行済み / 予定": trial,
        "評価エピソード": fraction(s.get("evaluated"), s.get("total_evaluations")),
        "最適化更新回数 / 世代": f"{field('updates')} / {field('generation')}",
        "最新評価 / 最高スコア": f"{field('score')} / {field('best')}",
        "現在の学習速度": rate,
        "経過 / 推定残り時間": f"{duration(elapsed)} / {duration(eta - now if eta else None)}",
        "終了予定（学習）": stamp(eta, UNKNOWN),
        "最終更新": stamp(s.get("updated")),
        "最新チェックポイント": field("checkpoint"),
        "実行 ID / PID": f"{field('run_id')} / {s.get('pid', DASH)}",
    }
    system = {
        "CPU / GPU / GPU 温度": f"{unit('cpu', '%')} / {unit('gpu', '%')} / {unit('temp', ' °C')}",
        "RAM 使用 / 空き": f"{gb('ram')} / {gb('free')}",
        "VRAM 使用 / 空き": f"{unit('vram', ' MiB')} / {unit('vfree', ' MiB')}",
        "Windows コミット残量": gb("commit"),
        "成果物 / ドライブ空き": (f"{size / 2**20:,.2f} MiB" if size is not None else DASH) + " / " + gb("drive"),
    }
    return overall, current, rows, system


class ResourceSampler:
    """Never run nvidia-smi or a recursive directory scan on Tk's event thread."""

    def __init__(self):
        self.target = None
        self.data = (None, {}, None)
        self.stop = threading.Event()
        threading.Thread(target=self._sample, daemon=True).start()

    def _sample(self):
        psutil.cpu_percent()
        last_scan = last_read = -100
        while not self.stop.wait(0.25):
            folder = self.target
            previous, _, size = self.data
            now = monotonic()
            if folder is None or (folder == previous and now - last_read < 5):
                continue
            try:
                hw = resources(folder)
                if folder != previous or now - last_scan >= 10:
                    size = directory_bytes(folder)
                    last_scan = now
                self.data = folder, hw, size
            except (OSError, psutil.Error):
                self.data = folder, {}, None
            last_read = now


class Dashboard:
    def __init__(self, window, outputs=OUTPUTS, selected=None):
        import tkinter as tk
        from tkinter import ttk

        self.window = window
        self.outputs = outputs.resolve()
        self.selected = selected.resolve() if selected else None
        self.sampler = ResourceSampler()
        self.timer = None
        self.labels = {}
        window.title("Snake Learning AI · 進捗モニター")
        window.geometry(f"720x{min(865, window.winfo_screenheight() - 90)}")
        window.minsize(565, 460)
        window.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style()
        style.theme_use("clam")
        ink, muted, bg = "#193447", "#4a6171", "#edf2f4"
        style.configure(".", font=("Yu Gothic UI", 10), background=bg, foreground=ink)
        style.configure("Card.TFrame", background="white")
        style.configure("Card.TLabel", background="white", foreground=ink)
        style.configure("Key.TLabel", background="white", foreground=muted)
        style.configure("Head.TLabel", font=("Yu Gothic UI", 16, "bold"))
        style.configure("Group.TLabel", font=("Yu Gothic UI", 11, "bold"), foreground="#116955")
        style.configure("TButton", padding=(9, 4))
        style.configure("TCombobox", padding=4, arrowsize=14)
        for kind, color in (("All", "#16846e"), ("Trial", "#337aae")):
            style.configure(kind+".Horizontal.TProgressbar", background=color, troughcolor="#d8e3e7",
                            borderwidth=0, lightcolor=color, darkcolor=color, thickness=10)

        top = ttk.Frame(window, padding=(18, 12, 18, 5))
        top.pack(fill="x")
        self.title = ttk.Label(top, text="進捗モニター", style="Head.TLabel")
        self.title.pack(side="left")
        ttk.Button(top, text="フォルダー…", command=self.browse).pack(side="right")
        self.selector = ttk.Combobox(top, width=17, state="readonly")
        self.selector.pack(side="right", padx=8)
        self.selector.bind("<<ComboboxSelected>>", self.select)
        self.path = ttk.Label(window, foreground=muted, padding=(20, 0, 16, 5))
        self.path.pack(fill="x")
        self.banner = ttk.Label(window, padding=(16, 8), font=("Yu Gothic UI", 11, "bold"), justify="left")
        self.banner.pack(fill="x", padx=18)
        self.bars = []
        self.meter_titles = []
        meters = ttk.Frame(window, padding=(20, 6))
        meters.pack(fill="x")
        meters.columnconfigure(1, weight=1)
        for i, (name, kind) in enumerate((("全工程", "All"), ("全体学習", "All"), ("現試行", "Trial"))):
            caption = ttk.Label(meters, text=name, width=10)
            caption.grid(row=i, column=0, sticky="w")
            self.meter_titles.append(caption)
            meter = ttk.Progressbar(meters, maximum=100, style=kind+".Horizontal.TProgressbar")
            meter.grid(row=i, column=1, sticky="ew", pady=6)
            pct = ttk.Label(meters, text=DASH, width=11, anchor="e")
            pct.grid(row=i, column=2)
            self.bars.append((meter, pct))

        area = ttk.Frame(window)
        area.pack(fill="both", expand=True)
        canvas = tk.Canvas(area, background=bg, highlightthickness=0)
        scroll = ttk.Scrollbar(area, command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        stack = ttk.Frame(canvas, padding=(18, 0, 4, 12))
        frame_id = canvas.create_window((0, 0), window=stack, anchor="nw")
        stack.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))

        def resize(event):
            canvas.itemconfigure(frame_id, width=event.width)
            width = max(230, event.width - 245)
            for label in self.labels.values():
                label.configure(wraplength=width)
            self.banner.configure(wraplength=event.width - 70)
            self.path.configure(wraplength=event.width - 40)

        canvas.bind("<Configure>", resize)
        window.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-int(e.delta / 120), "units")
                    if canvas.bbox("all")[3] > canvas.winfo_height() else None)
        self.row_titles = {}
        for title, rows in zip(("作業進捗", "PC リソース"), values({"stage": "ready"}, {}, None)[2:]):
            ttk.Label(stack, text=title, style="Group.TLabel").pack(anchor="w", pady=(4, 5))
            card = ttk.Frame(stack, style="Card.TFrame", padding=(14, 7))
            card.pack(fill="x")
            card.columnconfigure(1, weight=1)
            for i, key in enumerate(rows):
                caption = ttk.Label(card, text=key, width=24, style="Key.TLabel")
                caption.grid(row=i, column=0, sticky="nw", pady=2)
                self.row_titles[key] = caption
                label = ttk.Label(card, style="Card.TLabel", justify="left")
                label.grid(row=i, column=1, sticky="w", pady=2)
                self.labels[key] = label
        self.refresh()

    def browse(self):
        from tkinter import filedialog
        name = filedialog.askdirectory(parent=self.window, initialdir=self.outputs, title="実験の出力先")
        if name:
            self.selected = Path(name)
            self.refresh()

    def select(self, _):
        index = self.selector.current()
        self.selected = self.choices[index] if index > 0 else None
        self.refresh()

    def refresh(self):
        if self.timer is not None:
            self.window.after_cancel(self.timer)
        try:
            self.render()
        finally:
            self.timer = self.window.after(GAP, self.refresh)

    def render(self):
        choices = [None, *available(self.outputs)]
        if self.selected not in choices:
            choices.append(self.selected)
        if getattr(self, "choices", []) != choices:
            self.choices = choices
            self.selector.configure(values=["自動（現在の実験）"] + [
                p.name if p.parent == self.outputs else str(p) for p in choices[1:]])
        self.selector.current(choices.index(self.selected))
        folder = self.selected or automatic(self.outputs)
        self.path.configure(text=str(folder) if folder else "対象の出力先を自動選択します")
        s = snapshot(folder)
        stage = s["stage"]
        self.title.configure(text=f"Phase {s.get('phase', DASH)}　進捗モニター")
        message = STAGES[stage]
        if stage == "waiting":
            message += f"　{ s.get('waiting_reason') or DASH }\n再開条件　{ s.get('resume_condition') or DASH }"
        elif s.get("error") or s.get("detail"):
            message += "　" + str(s.get("error") or s.get("detail"))[:300]
        background, foreground = ("#d9f0e8", "#115c50")
        if stage in ("ready", "waiting", "trained"):
            background, foreground = "#faefd0", "#735113"
        elif stage in ("error", "stale"):
            background, foreground = "#ffe1db", "#8d3026"
        self.banner.configure(text=message, background=background, foreground=foreground)
        self.sampler.target = folder or self.outputs
        previous, hardware, size = self.sampler.data
        if previous != self.sampler.target:
            hardware, size = {}, None
        overall, current, rows, system = values(s, hardware, size if folder else None)
        workflow = workflow_percent(s)
        media = s.get("phase") == "14.0"
        captions = ("全工程", "映像全体", "現素材") if media else ("全工程", "全体学習", "現試行")
        for label, caption in zip(self.meter_titles, captions):
            label.configure(text=caption)
        titles = {"学習方式": "出力フォルダ", "試行名 / 学習 seed": "生成ファイル",
                  "完了試行": "完成映像 / 予定",
                  "現試行・実行済み / 予定": "現素材・実行済み / 予定"} if media else {}
        if media:
            rows["学習方式"] = str(Path("artifacts/phase14-0").resolve())
            rows["試行名 / 学習 seed"] = s.get("trial") or DASH
        for key, label in self.row_titles.items():
            label.configure(text=titles.get(key, key))
        for (meter, pct), percent, total in zip(self.bars, (workflow or 0, overall, current),
                                                 (workflow is not None, s.get("total_transitions"), s.get("trial_total"))):
            meter["value"] = percent
            pct.configure(text=f"{percent:.2f}%" if total else DASH)
        for key, val in (rows | system).items():
            self.labels[key].configure(text=val)

    def close(self):
        self.sampler.stop.set()
        self.window.after_cancel(self.timer)
        self.window.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--phase")
    group.add_argument("--output", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    try:
        selected = phase_dir(OUTPUTS, args.phase) if args.phase else args.output
    except ValueError as exc:
        parser.error(str(exc))
    if args.once:
        folder = selected or automatic(OUTPUTS)
        s = snapshot(folder)
        hardware = resources(folder or OUTPUTS)
        hardware["cpu"] = psutil.cpu_percent(interval=0.1)
        rows = values(s, hardware, directory_bytes(folder) if folder else None)
        print(json.dumps({"output": str(folder) if folder else None, "state": s, "label": STAGES[s["stage"]],
                          "overall": rows[0], "trial": rows[1], "fields": rows[2] | rows[3]}, indent=2))
        return
    import tkinter as tk
    window = tk.Tk()
    Dashboard(window, selected=selected)
    window.mainloop()


if __name__ == "__main__":
    main()
