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
    configure_window(root, settings)
    root.mainloop()


def configure_window(root: tk.Tk, settings) -> None:
    root.title("회의록 속기")
    root.geometry(f"860x245+{max(0, (root.winfo_screenwidth() - 860) // 2)}+32")
    root.minsize(470, 180)
    root.attributes("-topmost", True)
    root.configure(bg="#111827")
    ttk.Style(root).theme_use("clam")

    toolbar = ttk.Frame(root, padding=(12, 8))
    toolbar.pack(fill="x")
    ttk.Label(toolbar, text="마이크").pack(side="left", padx=(0, 6))
    mic_box = ttk.Combobox(toolbar, state="readonly", width=25)
    mic_box.pack(side="left", padx=(0, 6))
    status = tk.StringVar(value="준비")
    usage = tk.StringVar()

    panel = ttk.Frame(root, padding=(12, 8))
    panel.pack(fill="x", side="bottom")
    ttk.Label(panel, textvariable=status).pack(side="left")
    ttk.Label(panel, textvariable=usage).pack(side="right")

    captions = ttk.Frame(root)
    captions.pack(expand=True, fill="both")
    scroll = ttk.Scrollbar(captions)
    scroll.pack(side="right", fill="y")
    view = tk.Text(
        captions, wrap="word", height=5, bg="#111827", fg="#f8fafc",
        font=("Malgun Gothic", 16), padx=16, pady=8, relief="flat", state="disabled",
        yscrollcommand=scroll.set,
    )
    view.pack(expand=True, fill="both")
    scroll.configure(command=view.yview)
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
        selected = mic_box.current()
        previous = microphones[selected - 1].id if selected > 0 else None
        try:
            microphones = [d for d in list_devices() if not d.loopback]
            mic_box["values"] = ["마이크 끔", *(d.name for d in microphones)]
        except Exception as exc:
            microphones = []
            mic_box["values"] = ["마이크 끔"]
            status.set(str(exc))
        restored = next((i for i, d in enumerate(microphones, 1) if d.id == previous), 0)
        mic_box.current(restored)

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
        if not confirm_save():
            return
        transcript = Transcript()
        render()
        save_button.configure(state="disabled")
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
        if not transcript.final:
            return False
        documents = Path.home() / "Documents"
        path = filedialog.asksaveasfilename(
            title="전사 저장", defaultextension=".txt", filetypes=[("텍스트 파일", "*.txt")],
            initialdir=documents if documents.is_dir() else Path.home(),
            initialfile="회의록 속기.txt", parent=root,
        )
        if not path:
            return False
        try:
            transcript.save(Path(path))
        except OSError as exc:
            messagebox.showerror("저장 오류", str(exc), parent=root)
            return False
        return True

    def confirm_save():
        if not transcript.has_unsaved:
            return True
        answer = messagebox.askyesnocancel("전사 저장", "현재 전사를 TXT 파일로 저장할까요?", parent=root)
        return answer is False or (answer is True and save())

    def poll():
        nonlocal running, closing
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
            save_button.configure(state="normal" if transcript.final else "disabled")
        if closing and not running:
            closing = False
            if confirm_save():
                root.destroy()
                return
        root.after(60, poll)

    def close():
        nonlocal closing
        if running:
            closing = True
            stop.set()
            start.configure(state="disabled")
        elif confirm_save():
            root.destroy()

    refresh = ttk.Button(toolbar, text="장치 새로 고침", command=refresh_mics)
    refresh.pack(side="left")
    save_button = ttk.Button(toolbar, text="TXT 저장", command=save, state="disabled")
    save_button.pack(side="right")
    start = ttk.Button(toolbar, text="시작", command=control)
    start.pack(side="right", padx=(0, 8))
    pinned = tk.BooleanVar(value=True)
    ttk.Checkbutton(
        panel, text="항상 위", variable=pinned,
        command=lambda: root.attributes("-topmost", pinned.get()),
    ).pack(side="left", padx=(12, 0))
    refresh_mics()
    root.bind("<Control-s>", lambda _: save())
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(60, poll)
