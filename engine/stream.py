"""Polite, rate-limit-safe in-memory 1 FPS video streamer.

The video is fetched with one HTTP GET into memory, then decoded with
keyframe-only skipping.  This removes per-frame HTTP range seeking and most
B/P-frame decode work without hammering the host.
"""

import io
import os
import random
import time

import av
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)
DEFAULT_WORKERS = 6
DEFAULT_TIMEOUT = (10, 60)
BACKOFF_STEPS = (1.0, 2.0, 4.0, 8.0)
RETRY_STATUSES = (429, 503)


def build_session(pool_size=6):
    """Session with a small connection pool that also sets a browser UA."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
            "Accept-Encoding": "identity",
            "Connection": "keep-alive",
        }
    )
    retry = Retry(
        total=0,
        status_forcelist=(),
        redirect=True,
    )
    adapter = HTTPAdapter(
        pool_connections=pool_size,
        pool_maxsize=pool_size,
        max_retries=retry,
    )
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


_DEFAULT_SESSION = build_session(DEFAULT_WORKERS)


def is_url(source):
    return isinstance(source, str) and (
        source.startswith("http://") or source.startswith("https://")
    )


def _backoff(attempt, response=None):
    """Sleep 1s, 2s, 4s, 8s with jitter; honor a Retry-After header."""
    delay = BACKOFF_STEPS[min(attempt, len(BACKOFF_STEPS) - 1)]
    if response is not None:
        header = response.headers.get("Retry-After")
        if header:
            try:
                delay = max(delay, float(header))
            except ValueError:
                pass
    time.sleep(delay * (0.75 + random.random() * 0.5))


def fetch_bytes(source, session=None, timeout=DEFAULT_TIMEOUT, cache_path=None):
    """Return the full compressed payload for a URL or a local path.

    Rate limits (429/503) are retried with exponential jitter backoff.  When
    ``cache_path`` is given, the payload is written to ``cache_path + ".part"``
    and only renamed after it is complete, so a stopped run resumes cleanly.
    """
    if not is_url(source):
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "rb") as handle:
                return handle.read()
        with open(source, "rb") as handle:
            return handle.read()

    if cache_path and os.path.exists(cache_path) and os.path.getsize(cache_path) > 1024:
        with open(cache_path, "rb") as handle:
            return handle.read()

    sess = session if session is not None else _DEFAULT_SESSION
    last_error = None
    for attempt in range(len(BACKOFF_STEPS) + 1):
        response = None
        try:
            with sess.get(
                source, timeout=timeout, headers={"User-Agent": USER_AGENT}
            ) as response:
                if response.status_code in RETRY_STATUSES:
                    _backoff(attempt, response)
                    continue
                response.raise_for_status()
                payload = response.content
            if not payload:
                raise ValueError("Empty response body from %s" % source)
            if cache_path:
                parent = os.path.dirname(cache_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                part = cache_path + ".part"
                with open(part, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(part, cache_path)
            return payload
        except Exception as exc:
            last_error = exc
            if attempt < len(BACKOFF_STEPS):
                _backoff(attempt)
    raise last_error


def _video_stream(container):
    streams = [s for s in container.streams if s.type == "video"]
    if not streams:
        raise ValueError("No video stream found")
    return streams[0]


def _decode(container, size=96, keyframe_only=True):
    """Decode frames as small RGB arrays with their timestamps."""
    stream = _video_stream(container)
    stream.thread_type = "AUTO"
    try:
        stream.codec_context.skip_frame = "NONKEY" if keyframe_only else "DEFAULT"
    except Exception:
        pass

    time_base = float(stream.time_base) if stream.time_base is not None else 0.0
    frames = []
    stamps = []
    last_bucket = -1

    for frame in container.decode(stream):
        if frame.pts is not None and time_base > 0.0:
            t_sec = float(frame.pts) * time_base
        elif frame.time is not None:
            t_sec = float(frame.time)
        else:
            t_sec = float(len(frames))

        if not keyframe_only:
            bucket = int(t_sec)
            if bucket == last_bucket:
                continue
            last_bucket = bucket

        frames.append(frame.to_ndarray(width=size, height=size, format="rgb24"))
        stamps.append(t_sec)

    if not frames:
        return np.zeros((0, size, size, 3), dtype=np.uint8), np.zeros(0, np.float32)
    return np.stack(frames, axis=0), np.asarray(stamps, dtype=np.float32)


def align_to_seconds(frames, stamps, duration):
    """Hold each decoded frame onto an exact 1-second grid ``0 .. n-1``."""
    if frames.shape[0] == 0:
        return frames

    if duration and float(duration) > 0:
        steps = max(1, int(float(duration)))
    else:
        steps = max(1, int(np.ceil(float(stamps.max()) + 1e-6)))

    grid = np.arange(steps, dtype=np.float32)
    order = np.argsort(stamps, kind="stable")
    sorted_stamps = stamps[order]
    nearest = np.searchsorted(sorted_stamps, grid)
    nearest = np.clip(nearest, 0, len(sorted_stamps) - 1)
    left = np.clip(nearest - 1, 0, len(sorted_stamps) - 1)
    pick_left = np.abs(sorted_stamps[left] - grid) <= np.abs(
        sorted_stamps[nearest] - grid
    )
    chosen = np.where(pick_left, left, nearest)
    return frames[order[chosen]]


def stream_1fps(
    source,
    duration=None,
    size=(96, 96),
    session=None,
    timeout=DEFAULT_TIMEOUT,
    cache_path=None,
):
    """Return decoded RGB frames on a 1-second grid as ``uint8 [T, H, W, 3]``."""
    width = int(size[0])
    height = int(size[1])
    payload = fetch_bytes(
        source, session=session, timeout=timeout, cache_path=cache_path
    )

    keyframes = None
    keyframe_stamps = None
    with av.open(io.BytesIO(payload)) as container:
        keyframes, keyframe_stamps = _decode(container, size=width, keyframe_only=True)

    if keyframes.shape[0] >= 2:
        frames = align_to_seconds(keyframes, keyframe_stamps, duration)
        return np.ascontiguousarray(frames)

    full = None
    full_stamps = None
    with av.open(io.BytesIO(payload)) as container:
        full, full_stamps = _decode(container, size=width, keyframe_only=False)

    return np.ascontiguousarray(align_to_seconds(full, full_stamps, duration))


def stream_frames(
    source,
    size=96,
    timeout=DEFAULT_TIMEOUT,
    session=None,
    duration=None,
    cache_path=None,
):
    """Backwards compatible wrapper returning ``(frames, timestamps)``."""
    frames = stream_1fps(
        source,
        duration=duration,
        size=(size, size),
        session=session,
        timeout=timeout,
        cache_path=cache_path,
    )
    return frames, np.arange(frames.shape[0], dtype=np.float32)
