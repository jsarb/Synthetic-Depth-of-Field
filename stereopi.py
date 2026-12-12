"""Read the StereoPi OS side-by-side H.264 preview without opening the cameras again."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Condition, Event, Thread
from time import monotonic

import av
import cv2
import numpy as np
from websockets.sync.client import connect

DEFAULT_URL = 'ws://stereopi.local:8080'


@dataclass(frozen=True)
class StereoFrame:
    sequence: int
    received: float
    bgr: np.ndarray


class StereoPiStream:
    """Decode continuously and deliver the newest paired image to a slower consumer."""

    def __init__(self, url=DEFAULT_URL):
        self.url = url
        self._changed = Condition()
        self._stop = Event()
        self._thread = Thread(target=self._receive, name='StereoPi stream', daemon=True)
        self._frame = None
        self._times = deque(maxlen=120)
        self._status = 'Connecting to StereoPi'
        self._sequence = 0

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thread.join(timeout=5)

    def read(self, after=0, timeout=0.0):
        with self._changed:
            ready = self._changed.wait_for(
                lambda: self._frame is not None and self._frame.sequence > after, timeout)
            return self._frame if ready else None

    def status(self):
        with self._changed:
            times = self._times
            fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0
            return self._status, self._sequence, fps

    def _receive(self):
        while not self._stop.is_set():
            try:
                self._decode()
            except (OSError, ValueError, av.error.FFmpegError, EOFError) as error:
                with self._changed:
                    self._status = f'Reconnecting | {type(error).__name__}: {error}'
                    self._times.clear()
                self._stop.wait(0.5)

    def _decode(self):
        from websockets.exceptions import WebSocketException

        try:
            with connect(self.url, proxy=None, compression=None, open_timeout=3,
                         close_timeout=0.5, ping_interval=None) as socket:
                codec = av.CodecContext.create('h264', 'r')
                # Avoid frame-thread buffering. A client may join before the next keyframe.
                codec.thread_count = 1
                while not self._stop.is_set():
                    payload = socket.recv(timeout=3)
                    if not isinstance(payload, bytes):
                        continue
                    for packet in codec.parse(payload):
                        try:
                            decoded = codec.decode(packet)
                        except av.error.InvalidDataError:
                            continue
                        for image in decoded:
                            frame = image.to_ndarray(format='bgr24')
                            received = monotonic()
                            with self._changed:
                                self._sequence += 1
                                self._frame = StereoFrame(self._sequence, received, frame)
                                self._times.append(received)
                                self._status = 'Live USB feed'
                                self._changed.notify_all()
        except WebSocketException as error:
            raise ConnectionError(str(error)) from error


def split_stereo(bgr, rotate=True, swap=True):
    if bgr.ndim != 3 or bgr.shape[1] % 2:
        raise ValueError('Expected one color frame with two equal side-by-side views')
    left, right = np.split(bgr, 2, axis=1)
    if swap:
        left, right = right, left
    if rotate:
        left = cv2.rotate(left, cv2.ROTATE_180)
        right = cv2.rotate(right, cv2.ROTATE_180)
    return np.ascontiguousarray(left), np.ascontiguousarray(right)
