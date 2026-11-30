"""Bounded streaming transcription, independent of the source and frontend."""
from dataclasses import dataclass

import numpy as np

from app.models import RATE, ConvTasNet, PyannoteSegmentation, Settings, SherpaEmbedding, load_recognizer
from app.tracking import SpeakerTracker


@dataclass(frozen=True)
class TranscriptEvent:
    speaker: str
    text: str
    start: int
    end: int
    final: bool


@dataclass
class Utterance:
    stream: object
    start: int
    end: int
    partial: str = ""


class Transcription:
    def __init__(self, settings: Settings, segmenter, embedding, separator, recognizer, emit):
        self.segmenter = segmenter
        self.separator = separator
        self.recognizer = recognizer
        self.emit = emit
        self.tracker = SpeakerTracker(embedding, settings.speaker_threshold, settings.max_speakers)
        self.hop = round(settings.hop_seconds * RATE)
        self.lookahead = round(settings.lookahead_seconds * RATE)
        self.context = round(settings.separation_context_seconds * RATE)
        self.endpoint = round(settings.endpoint_seconds * RATE)
        if self.hop < 1 or self.hop + self.lookahead + self.context > self.segmenter.window:
            raise ValueError("The segmentation window cannot cover this hop and context.")
        self.position = 0
        self.buffer_start = 0
        self.buffer = np.empty(0, dtype=np.float32)
        self.active: dict[str, Utterance] = {}
        self.finished = False
        self.overlap_samples = 0

    @classmethod
    def load(cls, settings: Settings, emit) -> "Transcription":
        settings.check_files()
        return cls(
            settings,
            PyannoteSegmentation(settings.models["segmentation"], settings.threads),
            SherpaEmbedding(settings.models["embedding"], settings.threads),
            ConvTasNet(settings.models["separation"], settings.separator_device, settings.threads),
            load_recognizer(settings), emit,
        )

    def push(self, audio: np.ndarray) -> None:
        if self.finished:
            raise RuntimeError("Cannot add audio after finishing.")
        for offset in range(0, len(audio), self.hop):
            self.buffer = np.concatenate((self.buffer, audio[offset:offset + self.hop]))
            self.process(flush=False)

    def finish(self) -> None:
        if not self.finished:
            self.process(flush=True)
            for speaker in list(self.active):
                self.finish_speaker(speaker)
            self.finished = True

    def skip_gap(self, samples: int) -> None:
        self.process(flush=True)
        for speaker in list(self.active):
            self.finish_speaker(speaker)
        self.position += samples
        self.buffer_start = self.position
        self.buffer = np.empty(0, dtype=np.float32)
        self.tracker.previous = None
        self.tracker.last_separation = None

    def process(self, flush: bool) -> None:
        end = self.buffer_start + len(self.buffer)
        while self.position < end and (flush or end - self.position >= self.hop + self.lookahead):
            commit_end = min(self.position + self.hop, end)
            window_end = commit_end + self.lookahead
            window_start = window_end - self.segmenter.window
            left = max(0, window_start, self.buffer_start)
            right = min(end, window_end)
            audio = np.zeros(self.segmenter.window, dtype=np.float32)
            audio[left - window_start:right - window_start] = (
                self.buffer[left - self.buffer_start:right - self.buffer_start]
            )
            region = slice(self.position - window_start, commit_end - window_start)
            self.commit(audio, window_start, region)
            self.position = commit_end
        keep_from = max(self.buffer_start, self.position - self.segmenter.window)
        self.buffer = self.buffer[keep_from - self.buffer_start:].copy()
        self.buffer_start = keep_from

    def commit(self, audio: np.ndarray, start: int, region: slice) -> None:
        # Skip pure silence, while keeping the timeline advancing for endpointing.
        if np.max(np.abs(audio[region])) >= 1e-5:
            activity = self.segmenter.activity(audio)
            assignment = self.tracker.identify(audio, activity, start, region)
            committed = activity[region]
            boundaries = np.flatnonzero(np.any(committed[1:] != committed[:-1], axis=1)) + region.start + 1
            cuts = [region.start, *boundaries, region.stop]
            for first, last in zip(cuts, cuts[1:]):
                speakers = tuple(assignment[int(i)] for i in np.flatnonzero(activity[first]))
                if len(speakers) == 1:
                    self.feed(speakers[0], start + first, audio[first:last])
                elif len(speakers) == 2:
                    self.overlap_samples += last - first
                    left, right = max(0, first - self.context), min(len(audio), last + self.context)
                    separated = self.separator(audio[left:right])
                    if separated.shape != (2, right - left):
                        raise ValueError(f"Unexpected separator output: {separated.shape}")
                    speech = slice(first - left, last - left)
                    # Use surrounding context for short overlaps without committing it to ASR.
                    evidence = speech if last - first >= RATE * 0.35 else slice(None)
                    matched = self.tracker.assign_separation(separated, speakers, start + left, evidence)
                    for name, channel in matched.items():
                        self.feed(name, start + first, channel[speech])

        self.decode(list(self.active.values()))
        for speaker, item in list(self.active.items()):
            if start + region.stop - item.end >= self.endpoint or item.end - item.start >= RATE * 20:
                self.finish_speaker(speaker)
            else:
                text = self.recognizer.get_result(item.stream).strip()
                if text != item.partial:
                    item.partial = text
                    self.emit(TranscriptEvent(speaker, text, item.start, item.end, False))

    def feed(self, speaker: str, start: int, audio: np.ndarray) -> None:
        item = self.active.get(speaker)
        if item is not None and start - item.end >= self.endpoint:
            self.finish_speaker(speaker)
            item = None
        if item is None:
            item = Utterance(self.recognizer.create_stream(), start, start)
            self.active[speaker] = item
        if start > item.end:
            item.stream.accept_waveform(RATE, np.zeros(start - item.end, dtype=np.float32))
        item.stream.accept_waveform(RATE, np.ascontiguousarray(audio, dtype=np.float32))
        item.end = start + len(audio)

    def finish_speaker(self, speaker: str) -> None:
        item = self.active.pop(speaker)
        item.stream.accept_waveform(RATE, np.zeros(RATE // 2, dtype=np.float32))
        item.stream.input_finished()
        self.decode([item])
        text = self.recognizer.get_result(item.stream).strip()
        if text or item.partial:
            self.emit(TranscriptEvent(speaker, text, item.start, item.end, True))

    def decode(self, items: list[Utterance]) -> None:
        streams = [item.stream for item in items]
        while ready := [stream for stream in streams if self.recognizer.is_ready(stream)]:
            self.recognizer.decode_streams(ready)
