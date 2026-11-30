"""A compact, always-on-top caption window for Windows."""
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from app.audio import list_devices
from app.session import Transcript, run_session


def launch(settings) -> None:
    root = tk.Tk()
    root.title("회의록 속기")
    root.geometry(f"860x245+{max(0, (root.winfo_screenwidth() - 860) // 2)}+32")
    root.minsize(470, 180)
    root.attributes("-topmost", True)
    root.configure(bg="#111827")
    ttk.Style(root).theme_use("clam")

    toolbar = ttk.Frame(root, padding=(12, 8))
    toolbar.pack(fill="x")
    ttk.Label(toolbar, text="시스템 오디오 +").pack(side="left", padx=(0, 6))
    mic_box = ttk.Combobox(toolbar, state="readonly", width=25)
    mic_box.pack(side="left", padx=(0, 6))
    status = tk.StringVar(value="준비")
    usage = tk.StringVar()

    panel = ttk.Frame(root, padding=(12, 8))
    panel.pack(fill="x", side="bottom")
    ttk.Label(panel, textvariable=status).pack(side="left")
    ttk.Label(panel, textvariable=usage).pack(side="right")

    view = tk.Text(
        root, wrap="word", height=5, bg="#111827", fg="#f8fafc",
        font=("Malgun Gothic", 16), padx=16, pady=8, relief="flat", state="disabled",
    )
    view.pack(expand=True, fill="both")
    view.tag_config("partial", foreground="#a5b4fc")

    transcript = Transcript()
    events = SimpleQueue()
    stop = Event()
    running = False
    closing = False
    microphones = []
    last_render = None

    def refresh_mics():
        nonlocal microphones
        try:
            microphones = [d for d in list_devices() if not d.loopback]
            mic_box["values"] = ["마이크 끔", *(d.name for d in microphones)]
        except Exception as exc:
            microphones = []
            mic_box["values"] = ["마이크 끔"]
            status.set(str(exc))
        mic_box.current(0)

    def render():
        nonlocal last_render
        final = sorted(transcript.final[-120:], key=lambda event: event.start)
        partial = sorted(transcript.partial.values(), key=lambda event: event.start)
        current = (final, partial)
        if current == last_render:
            return
        last_render = current
        at_bottom = view.yview()[1] >= 0.995
        old_scroll = view.yview()[0]
        view.configure(state="normal")
        view.delete("1.0", "end")
        for event in sorted(final + partial, key=lambda event: event.start):
            view.insert("end", f"{event.speaker}: {event.text}\n", "" if event.final else "partial")
        view.configure(state="disabled")
        if at_bottom:
            view.see("end")
        else:
            view.yview_moveto(old_scroll)

    def control():
        nonlocal running, transcript
        if running:
            stop.set()
            start.configure(state="disabled")
            status.set("마지막 발화 처리 중…")
            return
        transcript = Transcript()
        render()
        usage.set("")
        stop.clear()
        running = True
        selected = mic_box.current()
        microphone = microphones[selected - 1].id if selected > 0 else None
        status.set("모델 불러오는 중…")
        start.configure(text="중지")
        mic_box.configure(state="disabled")
        refresh.configure(state="disabled")

        def work():
            try:
                run_session(
                    settings, stop, lambda event: events.put(("text", event)),
                    lambda msg: events.put(("status", msg)),
                    lambda data: events.put(("metrics", data)), microphone=microphone,
                )
                events.put(("done", "중지됨"))
            except Exception as exc:
                events.put(("done", str(exc)))

        Thread(target=work, name="Transcription", daemon=True).start()

    def save():
        path = filedialog.asksaveasfilename(
            title="전사 저장", defaultextension=".txt", filetypes=[("텍스트 파일", "*.txt")],
            initialfile="회의록 속기.txt", parent=root,
        )
        if path:
            try:
                transcript.save(Path(path))
            except OSError as exc:
                messagebox.showerror("저장 오류", str(exc), parent=root)

    def poll():
        nonlocal running
        changed = False
        while True:
            try:
                kind, item = events.get_nowait()
            except Empty:
                break
            if kind == "text":
                transcript.update(item)
                changed = True
            elif kind == "metrics":
                gpu = "CPU 분리" if item.device == "cpu" else f"VRAM {item.vram_mib:.0f} MB"
                if item.gpu_percent is not None:
                    gpu = f"GPU {item.gpu_percent}% · {gpu}"
                dropped = f" · 유실 {item.dropped_frames:,} 샘플" if item.dropped_frames else ""
                usage.set(f"CPU {item.cpu_percent:.0f}% · {gpu}{dropped}")
            else:
                status.set(item)
                if kind == "done":
                    running = False
                    start.configure(text="시작", state="normal")
                    mic_box.configure(state="readonly")
                    refresh.configure(state="normal")
        if changed:
            render()
        if closing and not running:
            root.destroy()
        else:
            root.after(60, poll)

    def close():
        nonlocal closing
        if running:
            closing = True
            stop.set()
            start.configure(state="disabled")
        else:
            root.destroy()

    refresh = ttk.Button(toolbar, text="장치 새로 고침", command=refresh_mics)
    refresh.pack(side="left")
    ttk.Button(toolbar, text="TXT 저장", command=save).pack(side="right")
    start = ttk.Button(toolbar, text="시작", command=control)
    start.pack(side="right", padx=(0, 8))
    refresh_mics()
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(60, poll)
    root.mainloop()
