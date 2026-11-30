"""Shared session runner and transcript storage for the CLI and caption window."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
import time

from app.audio import BLOCK, LiveAudio, load_wav
from app.models import RATE, Settings
from app.pipeline import TranscriptEvent, Transcription


class Transcript:
    def __init__(self):
        self.final: list[TranscriptEvent] = []
        self.partial: dict[str, TranscriptEvent] = {}
        self.saved_count = 0

    @property
    def has_unsaved(self) -> bool:
        return len(self.final) > self.saved_count

    def update(self, event: TranscriptEvent) -> None:
        if event.final:
            self.partial.pop(event.speaker, None)
            if event.text:
                self.final.append(event)
        elif event.text:
            self.partial[event.speaker] = event
        else:
            self.partial.pop(event.speaker, None)

    def save(self, path: Path) -> None:
        ordered = sorted(self.final, key=lambda item: item.start)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
                temporary = Path(file.name)
                file.writelines(f"{item.speaker}: {item.text}\n" for item in ordered)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self.saved_count = len(ordered)


@dataclass(frozen=True)
class Metrics:
    elapsed: float
    audio_seconds: float
    processing_seconds: float
    overlap_seconds: float
    dropped_frames: int
    cpu_percent: float
    rss_mib: float
    gpu_percent: int | None
    vram_mib: float
    device: str

    @property
    def rtf(self) -> float:
        return self.processing_seconds / self.audio_seconds if self.audio_seconds else 0.0


def gpu_utilization(separator) -> int | None:
    if separator.device.type != "cuda":
        return None
    try:
        return separator.torch.cuda.utilization(separator.device)
    except Exception:
        # A missing or inaccessible NVML driver must not interrupt transcription.
        return None


def run_session(settings: Settings, stop: Event, emit, report, metrics,
                *, wav: Path | None = None, microphone: str | None = None) -> Metrics:
    import psutil

    report("모델 불러오는 중…")
    pipeline = Transcription.load(settings, emit)
    source = None
    if wav is None:
        source = LiveAudio(microphone, report)
        blocks = source.blocks(stop)
    else:
        audio = load_wav(wav)
        report(f"WAV 전사 중 · {wav.name}")
        blocks = (audio[i:i + BLOCK] for i in range(0, len(audio), BLOCK))

    process = psutil.Process()
    process.cpu_percent()
    started = time.perf_counter()
    update_at = started + 1.0
    audio_frames = 0
    inference, peak_rss = 0.0, 0.0

    def snapshot():
        nonlocal peak_rss
        peak_rss = max(peak_rss, process.memory_info().rss / 2**20)
        return Metrics(
            time.perf_counter() - started, audio_frames / RATE, inference,
            pipeline.overlap_samples / RATE, source.dropped if source else 0,
            process.cpu_percent(), peak_rss, gpu_utilization(pipeline.separator),
            pipeline.separator.used_bytes / 2**20, str(pipeline.separator.device),
        )

    try:
        for block in blocks:
            if wav is not None and stop.is_set():
                break
            start = time.perf_counter()
            if isinstance(block, int):
                pipeline.skip_gap(block)
            else:
                pipeline.push(block)
                audio_frames += len(block)
            inference += time.perf_counter() - start
            if time.perf_counter() >= update_at:
                metrics(snapshot())
                update_at = time.perf_counter() + 1.0
    finally:
        blocks.close()
        start = time.perf_counter()
        pipeline.finish()
        inference += time.perf_counter() - start
    result = snapshot()
    metrics(result)
    return result
