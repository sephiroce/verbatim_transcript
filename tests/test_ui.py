import time

import pytest

from app.audio import Device
from app.models import Settings
from app.pipeline import TranscriptEvent


def widgets(parent):
    for child in parent.winfo_children():
        yield child
        yield from widgets(child)


def wait_until(root, condition):
    deadline = time.monotonic() + 2
    while not condition():
        root.update()
        if time.monotonic() >= deadline:
            pytest.fail("Tk did not observe the worker event")
        time.sleep(0.01)


def test_caption_window_records_saves_and_preserves_transcript_when_restart_cancelled(monkeypatch, tmp_path):
    pytest.importorskip("tkinter")
    from app import ui

    try:
        root = ui.tk.Tk()
    except ui.tk.TclError:
        pytest.skip("This Tk unit test requires a display server such as Xvfb.")

    export = tmp_path / "회의록.txt"
    selected = []
    monkeypatch.setattr(ui, "list_devices", lambda: [Device("mic", "Desk Mic", False)])
    monkeypatch.setattr(ui.filedialog, "asksaveasfilename", lambda **_: str(export))
    monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda *_, **__: None)

    def transcribe(settings, stop, emit, report, metrics, *, microphone):
        selected.append(microphone)
        emit(TranscriptEvent("A", "초안", 0, 1, False))
        assert stop.wait(2)
        emit(TranscriptEvent("A", "저장할 문장", 0, 2, True))

    monkeypatch.setattr(ui, "run_session", transcribe)
    try:
        ui.configure_window(root, Settings({}))
        controls = {widget.cget("text"): widget for widget in widgets(root)
                    if isinstance(widget, ui.ttk.Button)}
        selector = next(widget for widget in widgets(root) if isinstance(widget, ui.ttk.Combobox))
        caption = next(widget for widget in widgets(root) if isinstance(widget, ui.tk.Text))
        contents = lambda: caption.get("1.0", "end")
        selector.current(1)
        controls["장치 새로 고침"].invoke()
        assert selector.current() == 1

        controls["시작"].invoke()
        wait_until(root, lambda: "초안" in contents())
        assert selected == ["mic"]
        controls["시작"].invoke()
        wait_until(root, lambda: "저장할 문장" in contents())
        assert controls["시작"].cget("text") == "시작"

        controls["시작"].invoke()
        assert "저장할 문장" in contents()
        assert selected == ["mic"]
        controls["TXT 저장"].invoke()
        assert export.read_text(encoding="utf-8") == "A: 저장할 문장\n"
    finally:
        root.destroy()
