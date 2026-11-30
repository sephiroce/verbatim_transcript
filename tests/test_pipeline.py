import numpy as np
import pytest

from app.models import RATE, Settings
from app.pipeline import Transcription


class Segmenter:
    window = 2 * RATE

    def activity(self, audio):
        # Values encode speaker A (0.1), speaker B (0.2), or a mixture (0.3).
        a = np.isclose(audio, 0.1) | np.isclose(audio, 0.3)
        b = np.isclose(audio, 0.2) | np.isclose(audio, 0.3)
        columns = np.column_stack((a, b))
        return columns[:, ::-1] if np.isclose(audio[-1], 0.2) else columns


def embedding(audio):
    if len(audio) < 64 or not audio.any():
        return None
    return np.array([1.0, 0.0]) if np.isclose(audio.mean(), 0.1) else np.array([0.0, 1.0])


class FakeStream:
    def __init__(self):
        self.audio = []
        self.ready = False
        self.finished = False
        self.result = ""

    def accept_waveform(self, rate, audio):
        assert rate == RATE
        assert not self.finished
        self.audio.append(audio.copy())
        self.ready = True

    def input_finished(self):
        self.finished = True


class Recognizer:
    def __init__(self):
        self.streams = []
        self.batch_sizes = []

    def create_stream(self):
        self.streams.append(FakeStream())
        return self.streams[-1]

    def decode_streams(self, streams):
        self.batch_sizes.append(len(streams))
        for stream in streams:
            stream.result = "안녕하세요"
            stream.ready = False

    def get_result(self, stream):
        return stream.result

    def is_ready(self, stream):
        return stream.ready


class Separator:
    def __init__(self):
        self.inputs = []

    def __call__(self, audio):
        self.inputs.append(audio)
        result = np.stack((np.full_like(audio, 0.1), np.full_like(audio, 0.2)))
        return result[::-1] if len(self.inputs) % 2 == 0 else result


def constant(value, seconds):
    return np.full(round(seconds * RATE), value, dtype=np.float32)


def pipeline():
    events = []
    separator = Separator()
    recognizer = Recognizer()
    settings = Settings(
        {}, hop_seconds=0.25, lookahead_seconds=0.25,
        separation_context_seconds=0.10, endpoint_seconds=0.20,
    )
    transcription = Transcription(settings, Segmenter(), embedding, separator, recognizer, events.append)
    return transcription, separator, recognizer, events


def test_single_speaker_partial_and_final_and_exact_sample_count():
    session, separator, recognizer, events = pipeline()
    session.push(constant(0.1, 0.58))
    assert any(not event.final for event in events)
    session.finish()
    session.finish()
    assert len(separator.inputs) == 0
    assert [(e.speaker, e.start, e.end) for e in events if e.final] == [("A", 0, round(0.58 * RATE))]
    assert len(recognizer.streams) == 1
    audio = np.concatenate(recognizer.streams[0].audio)
    assert np.allclose(audio[:round(0.58 * RATE)], 0.1)
    assert np.count_nonzero(audio) == round(0.58 * RATE)
    with pytest.raises(RuntimeError):
        session.push(constant(0.1, 0.1))


def test_overlap_separates_conditional_context_and_maps_swapped_channels():
    session, separator, recognizer, events = pipeline()
    signal = np.concatenate([
        constant(0.1, 0.50), constant(0.2, 0.25),
        constant(0.3, 0.50), constant(0.2, 0.25), constant(0.0, 0.23),
    ])
    for start in range(0, len(signal), 1317):
        session.push(signal[start:start + 1317])
    session.finish()
    assert len(separator.inputs) == 2
    assert np.isclose(separator.inputs[0][0], 0.2)
    assert np.isclose(separator.inputs[-1][-1], 0.2)
    assert session.overlap_samples == RATE // 2
    assert 2 in recognizer.batch_sizes
    final = [e for e in events if e.final]
    assert {event.speaker for event in final} == {"A", "B"}
    streams = [np.concatenate(stream.audio) for stream in recognizer.streams]
    for stream in streams:
        speech = stream[stream != 0]
        assert np.allclose(speech, speech[0])
    assert sum(np.count_nonzero(stream) for stream in streams) == 2 * RATE


def test_speaker_reappears_after_window_and_tail_is_not_lost():
    session, _, _, events = pipeline()
    session.push(np.concatenate([
        constant(0.1, 0.55), constant(0, 4), constant(0.2, 0.55),
        constant(0, 4), constant(0.1, 0.10),
    ]))
    assert len(session.buffer) <= session.segmenter.window + session.hop + session.lookahead
    session.finish()
    assert [event.speaker for event in events if event.final] == ["A", "B", "A"]
    assert session.position == round(9.2 * RATE)


def test_capture_gap_preserves_sample_time_and_flushes_prior_speech():
    session, _, _, events = pipeline()
    session.push(constant(0.1, 0.15))
    session.skip_gap(2 * RATE)
    session.push(constant(0.1, 0.15))
    session.finish()
    final = [e for e in events if e.final]
    assert [(e.speaker, e.start, e.end) for e in final] == [
        ("A", 0, 2400), ("A", 34400, 36800),
    ]
