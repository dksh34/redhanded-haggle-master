"""Fast stratified feature extraction for the Caught Slacking challenge.

One frame per second is streamed in memory (see ``engine/stream.py``), reduced
to cheap photometric / behavioral features, and cached per second.  Screen
thumbnails are cached separately for the neural experts.
"""

import argparse
import json
import os
import pickle
import random
import sys
import threading
import time
from collections import OrderedDict
from itertools import cycle
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd
import requests
import torch

from engine.color_light import (
    CONTEXT_BASE,
    CONTEXT_DELTA,
    CONTEXT_WINDOWS,
    add_temporal_context,
    frame_features,
)
from engine.stream import build_session, stream_1fps

BASE_FEATURE_COLS = [
    "motion",
    "spatial_sparsity",
    "center_border_ratio",
    "lab_l_mean",
    "lab_l_std",
    "dark_ui_fraction",
    "bright_screen_fraction",
    "saturation_mean",
    "saturation_std",
    "saturation_p90",
    "vibrant_fraction",
    "circular_hue_variance",
    "hsv_histogram_distance",
    "burstiness_10s",
    "burstiness_30s",
    "static_pause",
]


def _context_columns():
    columns = []
    for key in CONTEXT_BASE:
        for window in CONTEXT_WINDOWS:
            columns.append("%s_roll%ds_mean" % (key, window))
            columns.append("%s_roll%ds_std" % (key, window))
    for key in CONTEXT_DELTA:
        columns.append("%s_delta" % key)
        for window in CONTEXT_WINDOWS:
            columns.append("%s_delta_roll%ds_mean" % (key, window))
            columns.append("%s_delta_roll%ds_std" % (key, window))
    return columns


INTERACTION_COLS = [
    "motion_x_vibrant_ratio",
    "center_border_x_sparsity",
    "dark_minus_bright",
    "burst_ratio_10_30",
]


def add_interactions(frame):
    """Domain ratios and products that linear models cannot build alone."""
    vibrant_ratio = frame["vibrant_fraction"].astype(np.float32) / (
        frame["saturation_mean"].astype(np.float32) / 255.0 + 1e-3
    )
    frame["motion_x_vibrant_ratio"] = (
        frame["motion"].astype(np.float32) * vibrant_ratio
    )
    frame["center_border_x_sparsity"] = (
        frame["center_border_ratio"].astype(np.float32)
        * frame["spatial_sparsity"].astype(np.float32)
    )
    frame["dark_minus_bright"] = frame["dark_ui_fraction"].astype(
        np.float32
    ) - frame["bright_screen_fraction"].astype(np.float32)
    frame["burst_ratio_10_30"] = frame["burstiness_10s"].astype(np.float32) / (
        frame["burstiness_30s"].astype(np.float32) + 1e-4
    )
    return frame


FEATURE_COLS = BASE_FEATURE_COLS + _context_columns() + INTERACTION_COLS

TEMPORAL_COLS = ["motion", "motion_roll3_mean", "motion_roll7_mean", "rel_pos"]

FRAME_SIZE = 160
SCREEN_SIZE = 48
EMBED_MODEL = "mobilenetv3_small_050.lamb_in1k"
EMBED_SIZE = 160
EMBED_DIMS = 1024
EMBED_DTYPE = np.float16
DEFAULT_WORKERS = 6
CHECKPOINT_EVERY = 10
SCREEN_CHECKPOINT_EVERY = 500
REQUEST_TIMEOUT = (10, 60)
DEFAULT_TOTAL_VIDEOS = 1500
DEFAULT_POSITIVES = 800
DEFAULT_EXTRA_NEGATIVES = 1500
SCREEN_BUDGET_MB = 400


def download_video(url, dest, timeout=120, retries=2):
    """Download a JSON-batch video to ``dest`` unless it already exists."""
    import requests

    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return dest
    parent = os.path.dirname(dest)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = dest + ".part"
    last_error = None
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                with open(tmp, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            last_error = exc
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            time.sleep(1.0 * (attempt + 1))
    raise last_error


def safe_duration(record):
    try:
        value = record.get("duration")
        return 0.0 if value is None else float(value)
    except (TypeError, ValueError):
        return 0.0


def label_second(segments, second, duration):
    """1 when the [second, second + 1) bucket overlaps a clamped segment."""
    start_of_second = float(second)
    end_of_second = float(second) + 1.0
    for segment in segments or []:
        start = max(0.0, float(segment[0]))
        end = min(float(duration), float(segment[1]))
        if end <= start:
            continue
        if start_of_second < end and end_of_second > start:
            return 1
    return 0


def smooth_probabilities(probabilities, window=3):
    series = pd.Series(np.asarray(probabilities, dtype=float))
    return series.rolling(window, center=True, min_periods=1).mean().to_numpy()


def filter_short_runs(mask, min_len):
    result = np.asarray(mask, dtype=bool).copy()
    n = result.shape[0]
    i = 0
    while i < n:
        if not result[i]:
            i += 1
            continue
        j = i
        while j < n and result[j]:
            j += 1
        if (j - i) < min_len:
            result[i:j] = False
        i = j
    return result


def mask_to_segments(mask, duration):
    mask = np.asarray(mask, dtype=bool)
    segments = []
    i = 0
    n = mask.shape[0]
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < n and mask[j]:
            j += 1
        start = max(0.0, float(i))
        end = min(float(duration), float(j))
        if end > start:
            segments.append([round(start, 3), round(end, 3)])
        i = j
    return segments


def _merge_intervals(segments):
    intervals = []
    for start, end in segments:
        start = float(start)
        end = float(end)
        if end > start:
            intervals.append((start, end))
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def segment_iou(predicted, truth):
    predicted = _merge_intervals(predicted)
    truth = _merge_intervals(truth)
    if not predicted and not truth:
        return 1.0
    if not predicted or not truth:
        return 0.0
    i = 0
    j = 0
    intersection = 0.0
    while i < len(predicted) and j < len(truth):
        start = max(predicted[i][0], truth[j][0])
        end = min(predicted[i][1], truth[j][1])
        if end > start:
            intersection += end - start
        if predicted[i][1] < truth[j][1]:
            i += 1
        else:
            j += 1
    union = (
        sum(end - start for start, end in predicted)
        + sum(end - start for start, end in truth)
        - intersection
    )
    return 1.0 if union <= 0 else intersection / union


def probabilities_to_segments(
    probabilities, threshold, min_len, duration, window=3, merge_gap=0
):
    smoothed = smooth_probabilities(probabilities, window=window)
    mask = smoothed >= float(threshold)
    mask = filter_short_runs(mask, int(min_len))
    segments = mask_to_segments(mask, duration)
    if merge_gap > 0:
        merged = []
        for start, end in segments:
            if merged and float(start) - float(merged[-1][1]) <= float(merge_gap):
                merged[-1][1] = end
            else:
                merged.append([start, end])
        segments = merged
    return segments


STACK_EXTRA_COLS = ["neural_prob", "neural_roll3", "neural_roll9"]


def neural_roll(probabilities):
    """3 s and 9 s centered rolling means of a per-second probability."""
    series = pd.Series(np.asarray(probabilities, dtype=np.float64))
    roll3 = series.rolling(3, center=True, min_periods=1).mean().to_numpy()
    roll9 = series.rolling(9, center=True, min_periods=1).mean().to_numpy()
    return np.stack([roll3, roll9], axis=1).astype(np.float32)


def stack_matrix(tabular, neural_probabilities):
    """Tabular rows plus the neural stream and its rolling context."""
    rows = np.asarray(tabular, dtype=np.float32)
    neural = np.asarray(neural_probabilities, dtype=np.float32).reshape(-1)
    rolls = neural_roll(neural)
    return np.concatenate([rows, neural.reshape(-1, 1), rolls], axis=1).astype(
        np.float32
    )


def enrich_context(frame):
    """Add the current context and interaction columns to an older cache."""
    missing = [name for name in FEATURE_COLS if name not in frame.columns]
    if not missing:
        return frame
    context = [name for name in missing if name not in INTERACTION_COLS]
    if context:
        rows = frame[BASE_FEATURE_COLS].to_dict("records")
        add_temporal_context(rows)
        for name in context:
            frame[name] = np.asarray(
                [row[name] for row in rows], dtype=np.float32
            )
    if any(name in INTERACTION_COLS for name in missing):
        add_interactions(frame)
    return frame


def frame_table(rgb_frames, duration):
    """Per-second light features for an array of RGB frames."""
    rows = frame_features(rgb_frames)
    frame_df = pd.DataFrame(rows)

    motion = frame_df["motion"].astype(np.float32)
    frame_df["motion_roll3_mean"] = motion.rolling(3, min_periods=1).mean()
    frame_df["motion_roll7_mean"] = motion.rolling(7, min_periods=1).mean()
    frame_df["second"] = np.arange(frame_df.shape[0], dtype=np.int32)
    frame_df["rel_pos"] = frame_df["second"].astype(np.float64) / max(float(duration), 1e-6)
    frame_df["duration"] = float(duration)
    return frame_df


def screen_tensor(thumbs):
    """Expand [T, S, S, 3] thumbnails to a [T, 6, 96, 96] float tensor."""
    if thumbs.ndim == 4:
        layer = thumbs.astype(np.float32) / 255.0
    else:
        layer = np.zeros((0, SCREEN_SIZE, SCREEN_SIZE, 3), dtype=np.float32)
    steps = layer.shape[0]
    small = np.zeros((steps, SCREEN_SIZE, SCREEN_SIZE, 6), dtype=np.float32)
    if steps:
        small[:, :, :, :3] = layer
        small[1:, :, :, 3:] = np.abs(layer[1:] - layer[:-1])
    upscaled = np.zeros((steps, FRAME_SIZE, FRAME_SIZE, 6), dtype=np.float32)
    for index in range(steps):
        upscaled[index] = cv2.resize(
            small[index], (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_LINEAR
        )
    return np.transpose(upscaled, (0, 3, 1, 2)).astype(np.float32)


def build_embedder(pretrained=True):
    """MobileNetV3-Small body with no classifier head."""
    import timm

    model = timm.create_model(EMBED_MODEL, pretrained=pretrained, num_classes=0)
    model.eval()
    torch.set_num_threads(1)
    return model


_NORMALISATION = {}


def _normalisation(model):
    key = id(model)
    if key in _NORMALISATION:
        return _NORMALISATION[key]
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    try:
        import timm

        config = timm.data.resolve_model_data_config(model)
        mean = list(config["mean"])
        std = list(config["std"])
    except Exception:
        pass
    value = (
        np.asarray(mean, dtype=np.float32).reshape(1, 3, 1, 1),
        np.asarray(std, dtype=np.float32).reshape(1, 3, 1, 1),
    )
    _NORMALISATION[key] = value
    return value


def embed_frames(model, rgb_frames, batch_size=64):
    """One visual embedding per second, computed in batches."""
    if rgb_frames.shape[0] == 0:
        return np.zeros((0, EMBED_DIMS), dtype=EMBED_DTYPE)
    mean, std = _normalisation(model)
    mean_tensor = torch.from_numpy(mean)
    std_tensor = torch.from_numpy(std)
    outputs = []
    with torch.no_grad():
        for start in range(0, rgb_frames.shape[0], batch_size):
            chunk = np.asarray(
                rgb_frames[start:start + batch_size], dtype=np.float32
            ) / 255.0
            tensor = torch.from_numpy(np.transpose(chunk, (0, 3, 1, 2)))
            if tuple(tensor.shape[-2:]) != (EMBED_SIZE, EMBED_SIZE):
                tensor = torch.nn.functional.interpolate(
                    tensor,
                    size=(EMBED_SIZE, EMBED_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )
            tensor = (tensor - mean_tensor) / std_tensor
            outputs.append(model(tensor).numpy().astype(EMBED_DTYPE))
    return np.concatenate(outputs, axis=0)


def embedding_context(embeddings):
    """Cosine drift at 1, 3 and 7 seconds plus L2 velocity."""
    values = np.asarray(embeddings, dtype=np.float32)
    steps = values.shape[0]
    if steps == 0:
        return np.zeros((0, 4), dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True) + 1e-6
    unit = values / norms
    drift = np.zeros((steps, 3), dtype=np.float32)
    for column, lag in enumerate((1, 3, 7)):
        if steps <= lag:
            continue
        similarity = np.sum(unit[lag:] * unit[:-lag], axis=1)
        drift[lag:, column] = 1.0 - similarity
    velocity = np.zeros(steps, dtype=np.float32)
    if steps > 1:
        velocity[1:] = np.linalg.norm(values[1:] - values[:-1], axis=1)
    return np.concatenate([drift, velocity.reshape(-1, 1)], axis=1)


def _atomic_pickle(path, payload, is_frame=False):
    tmp = path + ".part"
    if is_frame:
        payload.to_pickle(tmp)
    else:
        with open(tmp, "wb") as handle:
            pickle.dump(payload, handle, protocol=4)
    with open(tmp, "rb") as handle:
        handle.flush()
    os.replace(tmp, path)


def video_features(rgb_frames, duration, embedder=None):
    """Build the per-second feature table, thumbnails and embeddings."""
    if rgb_frames.shape[0] == 0:
        raise RuntimeError("No decoded frames")
    if duration is None or float(duration) <= 0:
        duration = float(rgb_frames.shape[0])
    duration = float(duration)

    steps = int(rgb_frames.shape[0])
    if duration > steps + 0.5:
        steps = int(duration)
    thumbs = np.zeros((steps, SCREEN_SIZE, SCREEN_SIZE, 3), dtype=np.uint8)
    if rgb_frames.shape[0] != steps:
        source = rgb_frames
        picked = np.clip(
            (np.arange(steps) * rgb_frames.shape[0]) // max(steps, 1),
            0,
            rgb_frames.shape[0] - 1,
        )
        source = rgb_frames[picked]
    else:
        source = rgb_frames
    for index in range(steps):
        thumbs[index] = cv2.resize(
            source[index], (SCREEN_SIZE, SCREEN_SIZE), interpolation=cv2.INTER_AREA
        )

    frame_df = frame_table(source, duration)
    frame_df = frame_df.iloc[:steps].reset_index(drop=True)
    frame_df = add_interactions(frame_df)
    if embedder is not None:
        embeddings = embed_frames(embedder, source[:steps])
    else:
        embeddings = np.zeros((steps, EMBED_DIMS), dtype=EMBED_DTYPE)
    return frame_df, thumbs, embeddings


def _load_local_frames(videos_dir):
    """Offline frame cache: ``{video_id: [T, 160, 160, 3] uint8}``."""
    cache_path = os.path.join(videos_dir, "redhanded_frames.pkl")
    if not os.path.exists(cache_path):
        return {}
    with open(cache_path, "rb") as handle:
        entries = pickle.load(handle)
    return {str(entry["video_id"]): entry["frames"] for entry in entries}


def _process_record(
    record, session, embedder=None, local_frames=None,
    worker_index=0, thread_count=1, embed_lock=None
):
    acquired = False
    torch.set_num_threads(max(1, thread_count))
    duration = safe_duration(record)
    record_id = str(record["id"])
    try:
        if local_frames is not None and record_id in local_frames:
            frames = np.asarray(local_frames[record_id], dtype=np.uint8)
            frames = np.stack(
                [
                    cv2.resize(
                        f, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA
                    )
                    for f in frames
                ]
            )
        else:
            frames = stream_1fps(
                record["video_url"],
                duration=duration if duration > 0 else None,
                size=(FRAME_SIZE, FRAME_SIZE),
                session=session,
                timeout=REQUEST_TIMEOUT,
            )
        frame_df, thumbs, embeddings = video_features(
            frames,
            duration if duration > 0 else float(frames.shape[0]),
            embedder=None,
        )
        if acquired:
            embed_lock.release()
            acquired = False
        if embed_lock is not None:
            embed_lock.acquire()
            acquired = True
        embeddings = embed_frames(embedder, frames) if embedder is not None else np.zeros((len(frame_df), EMBED_DIMS), dtype=EMBED_DTYPE)
        effective = duration if duration > 0 else float(frames.shape[0])
        frame_df.insert(0, "video_id", record_id)
        frame_df.insert(1, "person", str(record.get("person", "")))
        frame_df["label"] = [
            label_second(record.get("segments", []), int(second), effective)
            for second in frame_df["second"]
        ]
        for column in frame_df.columns:
            if column not in ("video_id", "person"):
                frame_df[column] = frame_df[column].astype(np.float32)
        frame_df["second"] = frame_df["second"].astype(np.int32)
        frame_df["label"] = frame_df["label"].astype(np.int8)
        return frame_df, thumbs, embeddings, None
    except Exception as exc:
        return None, None, None, "%s: %s" % (record_id, exc)
    finally:
        if acquired:
            embed_lock.release()


def select_stratified_records(
    records,
    total=DEFAULT_TOTAL_VIDEOS,
    positives=DEFAULT_POSITIVES,
    seed=42,
):
    """Cover every person and keep all positive videos up to ``positives``."""
    rng = random.Random(seed)
    by_person = OrderedDict()
    for record in records:
        person = str(record.get("person", ""))
        by_person.setdefault(person, []).append(record)
    people = list(by_person.keys())
    rng.shuffle(people)

    positive_pool = [r for r in records if r.get("segments")]
    negative_pool = [r for r in records if not r.get("segments")]
    rng.shuffle(positive_pool)
    rng.shuffle(negative_pool)

    selected = []
    seen = set()

    def add(record):
        record_id = str(record["id"])
        if record_id in seen:
            return
        seen.add(record_id)
        selected.append(record)

    for record in positive_pool[:positives]:
        add(record)

    covered = set(str(record.get("person", "")) for record in selected)
    for person in people:
        if person in covered:
            continue
        candidates = sorted(by_person[person], key=lambda r: safe_duration(r))
        if candidates:
            add(candidates[len(candidates) // 2])
        covered.add(person)

    buckets = {}
    for record in negative_pool:
        duration = safe_duration(record)
        bucket = min(7, int(np.log2(max(duration, 1.0))))
        buckets.setdefault(bucket, []).append(record)

    order = []
    while len(order) < len(negative_pool):
        progressed = False
        for bucket in sorted(buckets):
            queue = buckets[bucket]
            while queue:
                candidate = queue.pop()
                if str(candidate["id"]) not in seen:
                    order.append(candidate)
                    progressed = True
                    break
        if not progressed:
            break

    for record in order:
        if len(selected) >= total:
            break
        add(record)

    rng.shuffle(selected)
    return selected


def select_extension_records(
    records, cached_ids, extra_negatives=DEFAULT_EXTRA_NEGATIVES, seed=42
):
    """Keep every cached video and add negatives to reach Haggle's prior."""
    selected = [r for r in records if str(r["id"]) in cached_ids]
    queues = OrderedDict()
    for record in records:
        if record.get("segments"):
            continue
        record_id = str(record["id"])
        if record_id in cached_ids:
            continue
        queues.setdefault(str(record.get("person", "")), []).append(record)
    rng = random.Random(seed)
    people = list(queues.keys())
    rng.shuffle(people)
    for person in people:
        rng.shuffle(queues[person])
    added = 0
    cursor = {person: 0 for person in people}
    active = list(people)
    while added < extra_negatives and active:
        progressed = False
        for person in list(active):
            queue = queues[person]
            position = cursor[person]
            if position >= len(queue):
                active.remove(person)
                continue
            selected.append(queue[position])
            cursor[person] = position + 1
            added += 1
            progressed = True
            if added >= extra_negatives:
                break
        if not progressed:
            break
    print(
        "Extension adds %d negatives across %d people"
        % (added, len(set(str(r.get("person", "")) for r in selected))),
        flush=True,
    )
    return selected


def build_features_cache(
    metadata_path="train.json",
    videos_dir="videos",
    cache_path="features_cache.pkl",
    screen_path="screen_cache.pkl",
    embed_path="embed_cache.pkl",
    total=DEFAULT_TOTAL_VIDEOS,
    positives=DEFAULT_POSITIVES,
    extra_negatives=0,
    workers=DEFAULT_WORKERS,
    force=False,
    offline_frames=False,
    refresh=False,
):
    with open(metadata_path, "r") as handle:
        records = json.load(handle)
    local_frames = _load_local_frames(videos_dir) if offline_frames else {}
    if local_frames:
        records = [r for r in records if str(r["id"]) in local_frames]
    cached_ids = set()
    try:
        if os.path.exists(cache_path):
            cached_ids = set(
                str(v) for v in pd.read_pickle(cache_path)["video_id"].unique()
            )
    except Exception:
        cached_ids = set()
        print("WARNING: corrupt feature cache ignored", flush=True)
    # With --extra-negatives, keep every ever-cached video AND the full
    # stratified base set (the base cache may hold only a partial run).
    if extra_negatives > 0:
        # Deterministic set: the stratified base plus a fixed negative
        # extension. Re-running resumes the same set, never grows it.
        base = select_stratified_records(
            records, total=total, positives=positives
        )
        base_ids = set(str(r["id"]) for r in base)
        selected = select_extension_records(
            records, base_ids, extra_negatives=extra_negatives
        )
    else:
        selected = select_stratified_records(
            records, total=total, positives=positives
        )
    people = set(str(record.get("person", "")) for record in selected)
    n_pos = sum(bool(record.get("segments")) for record in selected)
    print(
        "Selected %d videos: %d positive, %d negative, %d people"
        % (len(selected), n_pos, len(selected) - n_pos, len(people)),
        flush=True,
    )

    if force:
        for path in (cache_path, screen_path):
            if os.path.exists(path):
                os.remove(path)

    cached = pd.DataFrame()
    try:
        cached = pd.read_pickle(cache_path)
    except Exception:
        print("WARNING: feature cache unreadable; rebuild from embeddings", flush=True)
        cached = pd.DataFrame()
        selected_ids = set(str(record["id"]) for record in selected)
        # Rebuild feature rows is impossible without video bytes; reset so
        # the run re-extracts every selected video into a clean cache.
        cached = pd.DataFrame()
    else:
        selected_ids = set(str(record["id"]) for record in selected)
        if not cached.empty:
            cached = cached[
                cached["video_id"].astype(str).isin(selected_ids)
            ].reset_index(drop=True)
    screens = {}
    if os.path.exists(screen_path):
        with open(screen_path, "rb") as handle:
            screens = pickle.load(handle)
    embeddings = {}
    if os.path.exists(embed_path):
        with open(embed_path, "rb") as handle:
            embeddings = pickle.load(handle)
    if refresh and os.path.exists(embed_path):
        embeddings = {}

    # Keep cached feature rows even when embeddings lag; only embed-missing
    # selected videos are queued, and each successful result adds its rows.
    selected_ids = set(str(record["id"]) for record in selected)
    processed = set(str(v) for v in embeddings) & selected_ids
    if not cached.empty:
        cached = cached[
            cached["video_id"].astype(str).isin(selected_ids)
        ].reset_index(drop=True)
        cached_ids = set(cached["video_id"].astype(str).unique())
        processed = cached_ids & processed
    else:
        cached_ids = set()
    embeddings = {
        str(k): v for k, v in embeddings.items() if str(k) in selected_ids
    }
    pending = [
        r for r in selected
        if str(r["id"]) not in processed
    ]
    print(
        "%d videos pending (resume: %d with embeddings)"
        % (len(pending), len(processed)),
        flush=True,
    )

    if local_frames:
        print("Offline frame cache: %d videos" % len(local_frames), flush=True)

    embedder = build_embedder(pretrained=True)
    print("Visual embedder ready: %s" % EMBED_MODEL, flush=True)
    session = build_session(max(2, workers))
    frames = [cached] if not cached.empty else []
    errors = []
    start = time.time()
    completed = 0
    completed_start = len(processed)
    screen_bytes = sum(
        int(np.asarray(value).nbytes) for value in screens.values()
    )

    embed_lock = threading.Lock()
    # Screen thumbnails are legacy; do not spend disk or CPU on them.
    screens = {}
    screen_bytes = 0
    def _guarded(record, worker_index):
        return _process_record(
            record, session, embedder,
            local_frames, worker_index, max(1, workers), embed_lock
        ) 
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(
                _guarded, record, worker_index
            ): record
            for record, worker_index in zip(pending, cycle(range(workers)))
        }
        for future in as_completed(futures):
            frame_df, thumbs, video_embeddings, error = future.result()
            completed += 1
            if completed <= 5 or completed % 10 == 0:
                print(
                    "Done item %d id=%s ok=%s"
                    % (completed, str(futures[future]["id"]), not error),
                    flush=True,
                )
            if error:
                errors.append(error)
            elif frame_df is not None and not frame_df.empty:
                frame_id = str(frame_df["video_id"].iloc[0])
                if frame_id not in processed:
                    frames.append(frame_df)
                if video_embeddings is not None:
                    embeddings[frame_id] = video_embeddings
                    processed.add(frame_id)
                if thumbs is not None and screen_bytes < SCREEN_BUDGET_MB * 1024 * 1024:
                    pass
            if completed % CHECKPOINT_EVERY == 0 or completed == len(pending):
                elapsed = max(time.time() - start, 1e-6)
                merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
                _atomic_pickle(cache_path, merged, is_frame=True)
                _atomic_pickle(embed_path, embeddings)
                if completed % SCREEN_CHECKPOINT_EVERY == 0 or completed == len(pending):
                    pass
                print(
                    "Checkpoint %d/%d | %.2f videos/sec | %d rows | %d videos | %d embeddings | %.1f MB | failed %d"
                    % (
                        completed,
                        len(pending),
                        max(0, len(embeddings) - completed_start) / elapsed,
                        len(merged),
                        len(screens),
                        len(embeddings),
                        screen_bytes / (1024.0 * 1024.0),
                        len(errors),
                    ),
                    flush=True,
                )

    merged = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    _atomic_pickle(cache_path, merged, is_frame=True)
    _atomic_pickle(screen_path, screens)
    _atomic_pickle(embed_path, embeddings)
    elapsed = max(time.time() - start, 1e-6)
    saved_videos = merged["video_id"].nunique() if not merged.empty else 0
    print(
        "Saved %d rows for %d videos to %s (%d videos have screen thumbnails)"
        % (len(merged), saved_videos, cache_path, len(screens)),
        flush=True,
    )
    print(
        "Extraction speed: %.2f videos/sec (%.1f s for %d videos)"
        % (completed / elapsed, elapsed, completed),
        flush=True,
    )
    success_rate = 100.0 * completed / max(len(pending) + len(processed), 1)
    print(
        "Download success rate: %.1f%% (%d ok, %d failed)"
        % (100.0 - 100.0 * len(errors) / max(len(pending), 1), len(pending) - len(errors), len(errors)),
        flush=True,
    )
    print("Selected-video success rate: %.1f%%" % success_rate, flush=True)
    if errors:
        print("First failure: %s" % errors[0], flush=True)
    return merged


def extract_video_features(path, duration=None, embedder=None):
    """Inference-time features for one local video file."""
    frames = stream_1fps(path, duration=duration, size=(FRAME_SIZE, FRAME_SIZE))
    frame_df, thumbs, embeddings = video_features(
        frames, duration, embedder=embedder
    )
    for column in frame_df.columns:
        if column != "video_id":
            frame_df[column] = frame_df[column].astype(np.float32)
    return frame_df, thumbs, embeddings


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Extract Caught Slacking features")
    parser.add_argument("--metadata", default="train.json")
    parser.add_argument("--videos-dir", default="videos")
    parser.add_argument("--cache", default="features_cache.pkl")
    parser.add_argument("--screen-cache", default="screen_cache.pkl")
    parser.add_argument("--embed-cache", default="embed_cache.pkl")
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL_VIDEOS)
    parser.add_argument("--positives", type=int, default=DEFAULT_POSITIVES)
    parser.add_argument(
        "--extra-negatives", type=int, default=DEFAULT_EXTRA_NEGATIVES
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--offline-frames", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rebuild the embedding cache from scratch",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    build_features_cache(
        metadata_path=args.metadata,
        videos_dir=args.videos_dir,
        cache_path=args.cache,
        screen_path=args.screen_cache,
        embed_path=args.embed_cache,
        total=args.total,
        positives=args.positives,
        extra_negatives=args.extra_negatives,
        workers=args.workers,
        force=args.force,
        offline_frames=args.offline_frames,
        refresh=args.refresh,
    )


if __name__ == "__main__":
    main()
