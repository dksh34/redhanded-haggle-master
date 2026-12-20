"""Offline prediction for the RedHanded 10-engine ensemble."""

import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import torch

from engine.decoder import decode_segments
from engine.ensemble10 import VisionSequenceEngine, meta_matrix
from engine.router import video_summary
from extract_features import (
    FEATURE_COLS,
    TEMPORAL_COLS,
    build_embedder,
    embedding_context,
    enrich_context,
    extract_video_features,
    stack_matrix,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "model.joblib")
TORCH_PATH = os.path.join(BASE_DIR, "redhanded_engine.pt")


class _PCAProjection:
    """Project 1024-d embeddings to the fold-fitted 24-d subspace."""

    def __init__(self, mean, components):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.components = np.asarray(components, dtype=np.float32)

    def transform(self, values):
        values = np.asarray(values, dtype=np.float32)
        return (values - self.mean) @ self.components.T


def _build_vision(payload):
    pca = _PCAProjection(payload["pca_mean"], payload["pca_components"])
    engines = []
    for state in payload["vision_states"]:
        engine = VisionSequenceEngine(
            embed_dim=int(payload["vision_dim"]),
            scalar_dim=int(payload["scalar_dim"]),
            temporal_dim=int(payload["temporal_dim"]),
            hidden=int(payload["vision_hidden"]),
        )
        engine.load_state_dict(state)
        engine.eval()
        engines.append(engine)
    backbone = build_embedder(pretrained=False)
    backbone.load_state_dict(payload["backbone"])
    backbone.eval()
    return pca, engines, backbone


def _load_checkpoints():
    if not (os.path.exists(CHECKPOINT_PATH) and os.path.exists(TORCH_PATH)):
        return None
    try:
        bundle = joblib.load(CHECKPOINT_PATH)
        payload = torch.load(TORCH_PATH, map_location="cpu", weights_only=False)
        pca, engines, backbone = _build_vision(payload)
        bundle["_pca"] = pca
        bundle["_vision"] = engines
        bundle["_backbone"] = backbone
        bundle["_scalar_center"] = payload.get("scalar_center")
        bundle["_scalar_scale"] = payload.get("scalar_scale")
        bundle["_calibrators"] = payload.get("calibrators") or []
        return bundle
    except Exception as exc:
        print("WARNING: checkpoint unusable (%s)" % exc, file=sys.stderr)
        return None


_BUNDLE = _load_checkpoints()


def _vision_probabilities(embeddings, tabular):
    scalar_dim = int(_BUNDLE["scalar_dim"])
    temporal_dim = int(_BUNDLE["temporal_dim"])
    projected = _BUNDLE["_pca"].transform(embeddings)
    drift = embedding_context(embeddings)
    raw_scalars = tabular[:, :scalar_dim].astype(np.float32)
    center = _BUNDLE["_scalar_center"]
    scale = _BUNDLE["_scalar_scale"]
    if center is not None and scale is not None:
        raw_scalars = (raw_scalars - center) / scale
    scalars = torch.from_numpy(raw_scalars).unsqueeze(0)
    temporal = torch.from_numpy(
        np.concatenate(
            [tabular[:, scalar_dim:scalar_dim + temporal_dim], drift], axis=1
        ).astype(np.float32)
    ).unsqueeze(0)
    embed = torch.from_numpy(projected.astype(np.float32)).unsqueeze(0)
    total = np.zeros(embed.shape[1], dtype=np.float32)
    calibrators = _BUNDLE.get("_calibrators") or []
    with torch.no_grad():
        for index, engine in enumerate(_BUNDLE["_vision"]):
            raw = engine(embed, scalars, temporal).squeeze(0).numpy()
            if index < len(calibrators) and calibrators[index] is not None:
                slope, intercept = calibrators[index]
                z = np.clip(raw * slope + intercept, -30.0, 30.0)
                probs = 1.0 / (1.0 + np.exp(-z))
            else:
                probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
            total += probs.astype(np.float32)
    return total / max(len(_BUNDLE["_vision"]), 1)


def _meta_probabilities(engines, vision):
    offsets = np.asarray([0, int(engines.shape[0])], dtype=np.int64)
    features = meta_matrix(
        engines, vision, _BUNDLE["engine_weights"], offsets
    )
    return _BUNDLE["meta"].predict_proba(features)[:, 1]


def _gate_probability(summary):
    total = 0.0
    for gate in _BUNDLE["gate_states"]:
        total += float(gate.predict_proba(summary.reshape(1, -1))[0, 1])
    return total / max(len(_BUNDLE["gate_states"]), 1)


def predict(video_path, duration=None):
    """Return slacking segments as [start, end] pairs, or [] if none."""
    if _BUNDLE is None:
        raise RuntimeError(
            "Checkpoints not found. Train or copy model.joblib and "
            "redhanded_engine.pt first."
        )

    try:
        frame, thumbs, embeddings = extract_video_features(
            video_path, duration=duration, embedder=_BUNDLE["_backbone"]
        )
    except Exception:
        return []
    if frame is None or frame.empty or embeddings.shape[0] == 0:
        return []
    frame = enrich_context(frame)

    effective_duration = float(frame["duration"].iloc[0])
    if effective_duration <= 0:
        effective_duration = float(len(frame))
    steps = min(int(frame.shape[0]), int(embeddings.shape[0]))
    frame = frame.iloc[:steps].reset_index(drop=True)
    embeddings = embeddings[:steps]

    tabular = frame[_BUNDLE["tabular_cols"]].to_numpy(dtype=np.float32)
    summary = video_summary(
        tabular[:, :len(FEATURE_COLS)],
        tabular[:, len(FEATURE_COLS):len(FEATURE_COLS) + len(TEMPORAL_COLS)],
        effective_duration,
    )
    if _gate_probability(summary) < float(_BUNDLE["gate_threshold"]):
        return []

    vision = _vision_probabilities(embeddings, tabular)
    engines = _BUNDLE["engines"].predict(stack_matrix(tabular, vision))
    probability = _meta_probabilities(engines, vision)
    return decode_segments(
        probability,
        (
            _BUNDLE["high_thresh"],
            _BUNDLE["low_thresh"],
            _BUNDLE["switch_cost"],
            _BUNDLE["min_len"],
        ),
        effective_duration,
    )


def _load_json_input(path):
    with open(path, "r") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and "videos" in payload:
        return payload["videos"]
    if isinstance(payload, dict) and (
        "id" in payload or "video_url" in payload or "video_path" in payload
    ):
        return [payload]
    if isinstance(payload, dict):
        records = []
        for key, value in payload.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("id", key)
                records.append(item)
        return records
    if isinstance(payload, list):
        return payload
    raise ValueError("JSON input must be a list or an object with 'videos'")


def predict_records(records, videos_dir=None, limit=None):
    if videos_dir is None:
        videos_dir = BASE_DIR
    if limit:
        records = records[:int(limit)]

    results = []
    for index, record in enumerate(records):
        video_id = str(record.get("id", index))
        duration = record.get("duration")
        local_path = record.get("video_path")
        error = None
        try:
            if not local_path:
                url = record.get("video_url")
                if not url:
                    raise ValueError("record has neither video_path nor video_url")
                local_path = os.path.join(
                    videos_dir,
                    "videos",
                    "%s.mp4" % video_id,
                )
                from extract_features import download_video

                download_video(url, local_path)
            segments = predict(local_path, duration=duration)
        except Exception as exc:
            segments = []
            error = str(exc)
        item = {
            "id": record.get("id", video_id),
            "segments": segments,
            "duration": duration,
        }
        if error:
            item["error"] = error
        results.append(item)

    failures = [item for item in results if item.get("error")]
    if failures:
        print(
            "WARNING: %d/%d predictions failed" % (len(failures), len(results)),
            file=sys.stderr,
        )
        for item in failures[:5]:
            print("  %s: %s" % (item.get("id"), item.get("error")), file=sys.stderr)
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Predict Caught Slacking segments")
    parser.add_argument("input", help="Video file or JSON metadata file")
    parser.add_argument("--output", default=None)
    parser.add_argument("--videos-dir", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started = time.time()
    if args.input.lower().endswith(".json"):
        records = _load_json_input(args.input)
        payload = predict_records(
            records,
            videos_dir=args.videos_dir,
            limit=args.limit,
        )
    else:
        segments = predict(args.input, duration=args.duration)
        payload = {"video_path": args.input, "segments": segments}
        if args.duration is not None:
            payload["duration"] = args.duration

    text = json.dumps(payload, indent=2)
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(text)
        print("Wrote predictions to %s" % args.output)
    else:
        print(text)
    print("Elapsed: %.3f s" % (time.time() - started), file=sys.stderr)
    return payload


if __name__ == "__main__":
    main()
