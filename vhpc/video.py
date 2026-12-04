"""Video I/O: a background-threaded decoder that yields batches of frames.

Decoding runs in its own thread so the GPU never waits on the CPU decoder
(producer/consumer with a bounded queue). OpenCV releases the GIL inside
`VideoCapture.read`, so a Python thread gives real parallelism here.
"""
from __future__ import annotations

import queue
import threading
from typing import Iterator

import cv2
import numpy as np

_SENTINEL = object()


class ThreadedVideoReader:
    """Iterate over a video in batches of BGR uint8 frames shaped [n, H, W, 3]."""

    def __init__(self, path: str, batch_size: int = 16, queue_depth: int = 4,
                 max_frames: int | None = None, crop: tuple[int, int, int, int] | None = None):
        self.path = path
        self.batch_size = batch_size
        self.max_frames = max_frames
        self.crop = crop  # optional (x, y, w, h): crop on the CPU before batching
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {path}")
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        self._q: queue.Queue = queue.Queue(maxsize=queue_depth)
        self._thread: threading.Thread | None = None

    def _worker(self) -> None:
        cap = cv2.VideoCapture(self.path)
        buf: list[np.ndarray] = []
        count = 0
        try:
            while self.max_frames is None or count < self.max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if self.crop is not None:
                    x, y, w, h = self.crop
                    frame = frame[y:y + h, x:x + w]
                buf.append(frame)
                count += 1
                if len(buf) == self.batch_size:
                    self._q.put(np.stack(buf))
                    buf = []
            if buf:
                self._q.put(np.stack(buf))
        finally:
            cap.release()
            self._q.put(_SENTINEL)

    def __iter__(self) -> Iterator[np.ndarray]:
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        while True:
            item = self._q.get()
            if item is _SENTINEL:
                break
            yield item
        self._thread.join()


def load_frames(path: str, max_frames: int, crop=None) -> np.ndarray:
    """Decode up to `max_frames` frames into one array (used by benchmarks so that
    decode time does not pollute the compute measurements)."""
    frames = [b for b in ThreadedVideoReader(path, batch_size=64, max_frames=max_frames, crop=crop)]
    if not frames:
        raise RuntimeError(f"No frames decoded from {path}")
    return np.concatenate(frames, axis=0)


def iter_batches(frames: np.ndarray, batch_size: int) -> Iterator[np.ndarray]:
    for i in range(0, len(frames), batch_size):
        yield frames[i:i + batch_size]
