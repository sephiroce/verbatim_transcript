from threading import Lock
from collections import deque

import numpy as np
from scipy.io import wavfile

from app.audio import BLOCK, Endpoint, Mixer, load_wav
from app.models import RATE


def test_delayed_system_echo_is_removed_from_mic_mix():
    render = np.random.default_rng(3).normal(0, 0.1, (3, BLOCK)).astype(np.float32)
    mixer = Mixer()
    mixer.mix(render[0], None)
    delay = BLOCK // 3
    echo = np.r_[render[0][-delay:], render[1][:-delay]] * 0.5
    mic_voice = np.random.default_rng(4).normal(0, 0.011, BLOCK).astype(np.float32)
    result = mixer.mix(render[1], echo + mic_voice)
    np.testing.assert_allclose(result, render[1] + mic_voice, atol=0.001)


def test_independent_mic_signal_is_preserved():
    render, mic = np.random.default_rng(5).normal(0, 0.1, (2, BLOCK))
    np.testing.assert_allclose(Mixer().mix(render, mic), render + mic)


def test_endpoint_alignment_keeps_tail_for_next_block():
    endpoint = Endpoint.__new__(Endpoint)
    endpoint.lock = Lock()
    endpoint.blocks = deque([(-2, np.arange(6)), (7, np.array([10, 20, 30, 40]))])
    np.testing.assert_array_equal(endpoint.read(0, 8), [2, 3, 4, 5, 0, 0, 0, 10])
    np.testing.assert_array_equal(endpoint.read(8, 12), [20, 30, 40, 0])
    assert not endpoint.blocks


def test_wav_unsigned_stereo_is_centered_and_resampled(tmp_path):
    path = tmp_path / "silent.wav"
    wavfile.write(path, 48_000, np.full((4800, 2), 128, dtype=np.uint8))
    output = load_wav(path)
    assert len(output) == RATE // 10
    assert output.dtype == np.float32
    assert not output.any()


def test_wav_signed_stereo_is_downmixed(tmp_path):
    path = tmp_path / "tone.wav"
    wavfile.write(path, RATE, np.tile([8192, 16384], (RATE // 10, 1)).astype(np.int16))
    np.testing.assert_allclose(load_wav(path), 0.375)


def test_live_mixes_endpoints_refreshes_inventory_and_drains_on_stop(monkeypatch):
    from app import audio

    first = audio.Device("1", "Speaker", True)
    second = audio.Device("2", "Headset", True)
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    class Stop:
        stopped = False

        def is_set(self):
            return self.stopped

        def wait(self, seconds):
            advance(seconds)

    class FakeEndpoint:
        def __init__(self, device, epoch, report):
            self.device = device
            self.thread = self
            self.done = self
            self.closed = False

        def is_alive(self):
            return True

        def set(self):
            self.closed = True

        def join(self, timeout):
            assert self.closed

        def read(self, start, stop):
            return np.full(stop - start, 0.1 if self.device == first else 0.2, np.float32)

        def take_drops(self):
            return 0

    monkeypatch.setattr(audio.time, "perf_counter", lambda: elapsed)
    monkeypatch.setattr(audio.time, "sleep", advance)
    monkeypatch.setattr(audio, "Endpoint", FakeEndpoint)
    monkeypatch.setattr(audio, "list_devices", lambda: [first, second] if elapsed < 1 else [second])
    stop = Stop()
    messages = []
    live = audio.LiveAudio(None, messages.append)
    stream = live.blocks(stop)
    np.testing.assert_allclose(next(stream), 0.3)
    while elapsed < 1.1:
        block = next(stream)
    np.testing.assert_allclose(block, 0.2)
    assert messages == ["시스템 오디오 · 재생 장치 2개", "시스템 오디오 · 재생 장치 1개"]
    stop.stopped = True
    tail = list(stream)
    assert sum(len(block) for block in tail) >= 2 * BLOCK
    assert live.dropped == 0
