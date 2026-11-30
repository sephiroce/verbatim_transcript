"""Match rolling-window speaker labels and separator output to session IDs."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.models import RATE


class SpeakerTracker:
    def __init__(self, embedding, threshold: float, limit: int):
        self.embedding = embedding
        self.threshold = threshold
        self.limit = limit
        self.count = 0
        self.profiles: dict[str, np.ndarray] = {}
        self.provisional: dict[str, np.ndarray] = {}
        self.previous: tuple[int, dict[str, np.ndarray]] | None = None
        self.last_separation: tuple[int, dict[str, np.ndarray]] | None = None

    def identify(self, audio: np.ndarray, activity: np.ndarray, start: int,
                 region: slice) -> dict[int, str]:
        tracks = np.flatnonzero(activity[region].any(axis=0))
        if not len(tracks):
            return {}
        old_ids = [chr(ord("A") + i) for i in range(self.count)]
        scores = np.zeros((len(tracks), len(old_ids) + len(tracks)))
        profiles = {}
        solo = activity.sum(axis=1) == 1
        for row, track in enumerate(tracks):
            mask = activity[:, track]
            clean = audio[mask & solo]
            vector = self.embedding(clean[-3 * RATE:])
            profiles[track] = vector
            for col, name in enumerate(old_ids):
                similarity = max(
                    self.similarity(vector, self.profiles.get(name)),
                    self.similarity(vector, self.provisional.get(name)) * 0.96,
                )
                if similarity >= self.threshold:
                    scores[row, col] = similarity
                continuity = self.continuity(mask, name, start)
                if continuity >= 0.45:
                    scores[row, col] += min(continuity, 1.0)

        assignment = {}
        current = {}
        rows, cols = linear_sum_assignment(scores, maximize=True)
        # Label speakers based on their first activity in the committed span.
        order = sorted(zip(rows, cols), key=lambda pair: np.argmax(activity[region, tracks[pair[0]]]))
        for row, col in order:
            track = int(tracks[row])
            if col < len(old_ids) and scores[row, col] > 0:
                name = old_ids[col]
            elif self.count < self.limit:
                name = chr(ord("A") + self.count)
                self.count += 1
            else:
                name = "?" + str(track + 1)
            vector = profiles[track]
            if vector is not None and not name.startswith("?"):
                old = self.profiles.get(name)
                # Update only from clean single-speaker audio.
                if old is None or self.similarity(vector, old) >= self.threshold:
                    profile = vector if old is None else 0.85 * old + 0.15 * vector
                    self.profiles[name] = profile / np.linalg.norm(profile)
                    self.provisional.pop(name, None)
            assignment[track] = name
            current[name] = activity[:, track].copy()
        self.previous = start, current
        return assignment

    def continuity(self, mask: np.ndarray, name: str, start: int) -> float:
        if self.previous is None or name not in self.previous[1]:
            return 0.0
        previous_start, tracks = self.previous
        old, new = common_span(previous_start, tracks[name], start, mask)
        active = np.count_nonzero(old | new)
        if active < RATE * 0.08:
            return 0.0
        return np.count_nonzero(old & new) / active

    @staticmethod
    def similarity(first, second) -> float:
        return 0.0 if first is None or second is None else float(first @ second)

    def assign_separation(self, audio: np.ndarray, speakers: tuple[str, str],
                          start: int, speech: slice) -> dict[str, np.ndarray]:
        vectors = [self.embedding(channel[speech]) for channel in audio]
        scores = np.zeros((2, 2))
        for row, channel in enumerate(audio):
            for col, name in enumerate(speakers):
                profile = self.profiles.get(name, self.provisional.get(name))
                scores[row, col] = self.similarity(vectors[row], profile)
                if self.last_separation and name in self.last_separation[1]:
                    old_start, channels = self.last_separation
                    old, new = common_span(old_start, channels[name], start, channel)
                    if len(old) >= RATE * 0.035:
                        norm = np.linalg.norm(old) * np.linalg.norm(new)
                        if norm > 1e-5:
                            scores[row, col] += 0.8 * abs(float(old @ new) / norm)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        unconfirmed = (
            all(name in self.profiles for name in speakers)
            and not any(scores[row, col] >= self.threshold for row, col in zip(rows, cols))
        )
        matched = {}
        for row, col in zip(rows, cols):
            name = f"?{col + 1}" if unconfirmed else speakers[col]
            matched[name] = audio[row]
            if vectors[row] is not None and not name.startswith("?"):
                if name not in self.profiles and name not in self.provisional:
                    self.provisional[name] = vectors[row]
        self.last_separation = start, matched
        return matched


def common_span(a_start: int, a: np.ndarray, b_start: int, b: np.ndarray):
    start = max(a_start, b_start)
    end = min(a_start + len(a), b_start + len(b))
    if end <= start:
        return a[:0], b[:0]
    return a[start - a_start:end - a_start], b[start - b_start:end - b_start]
