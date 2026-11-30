import numpy as np

from app.models import RATE
from app.tracking import SpeakerTracker


def test_overlapping_windows_stabilize_ids_without_clean_embeddings():
    tracker = SpeakerTracker(lambda _: None, 0.65, 8)
    audio = np.zeros(RATE, dtype=np.float32)
    activity = np.zeros((RATE, 2), dtype=bool)
    activity[:RATE // 2, 0] = True
    activity[RATE // 2:, 1] = True
    assert tracker.identify(audio, activity, 0, slice(0, RATE)) == {0: "A", 1: "B"}
    assert tracker.identify(audio, activity[:, ::-1], 1, slice(0, RATE)) == {1: "A", 0: "B"}


def test_channel_permutation_resolved_from_shared_waveform_context():
    tracker = SpeakerTracker(lambda _: None, 0.65, 8)
    first = np.random.default_rng(1).normal(size=(2, RATE)).astype(np.float32)
    speakers = ("A", "B")
    tracker.assign_separation(first, speakers, 0, slice(None))
    second = first[::-1, RATE // 2:]
    matched = tracker.assign_separation(second, speakers, RATE // 2, slice(None))
    np.testing.assert_array_equal(matched["A"], first[0, RATE // 2:])
    assert not tracker.profiles


def test_no_speaker_is_reused_when_session_limit_is_reached():
    tracker = SpeakerTracker(lambda _: None, 0.65, 1)
    activity = np.ones((RATE, 2), dtype=bool)
    assert tracker.identify(np.zeros(RATE), activity, 0, slice(0, RATE)) == {0: "A", 1: "?2"}


def test_separation_does_not_force_an_unreliable_match_to_clean_profiles():
    tracker = SpeakerTracker(lambda _: np.array([0.0, 0.0, 1.0]), 0.65, 8)
    tracker.profiles = {"A": np.array([1.0, 0.0, 0.0]), "B": np.array([0.0, 1.0, 0.0])}
    channels = np.zeros((2, RATE))
    assert set(tracker.assign_separation(channels, ("A", "B"), 0, slice(None))) == {"?1", "?2"}
