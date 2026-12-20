import os
import tempfile
import time

import numpy as np

from engine.metrics import competition_f1, overlap
from engine.decoder import viterbi_decode
from engine.decoder import decode_segments
from engine.screen_net import ScreenNet, parameter_count
from engine.temporal_net import TemporalFlowNet, parameter_count as temporal_parameter_count


def test_metric_edges():
    assert overlap([], []) == 0.0
    assert overlap([[1.0, 3.0]], [[2.0, 4.0]]) == 1.0
    assert competition_f1([], []) == 1.0
    assert competition_f1([[1.0, 3.0]], [[1.0, 3.0]]) == 1.0


def test_metric_short_outside_duration():
    assert overlap([[0.0, 10.0]], [[12.0, 14.0]]) == 0.0
    assert competition_f1([[0.0, 5.0]], []) < 1.0


def test_decoder_clamps_and_filters():
    probabilities = np.full(8, 0.9, dtype=np.float32)
    segments = decode_segments(
        probabilities,
        (0.7, 0.4, 0.5, 2),
        duration=6.5,
    )
    assert segments == [[0.0, 6.5]]
    short = np.full(4, 0.9, dtype=np.float32)
    assert decode_segments(short, (0.7, 0.4, 0.5, 6), duration=4.0) == []
    empty = viterbi_decode(
        np.zeros(0, dtype=np.float32), 0.7, 0.4, 0.5, 2, 0.0
    )
    assert empty.shape[0] == 0


def test_architecture_parameter_limits():
    screen = ScreenNet(embed_dim=96)
    temporal = TemporalFlowNet(screen_dim=96, scalar_dim=16, hidden_dim=96)
    assert parameter_count(screen) < 450000
    assert temporal_parameter_count(temporal) < 300000


def test_corrupted_video_graceful():
    from engine.stream import stream_1fps
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
        handle.write(b"not a video")
        path = handle.name
    try:
        started = time.time()
        try:
            frames = stream_1fps(path)
        except Exception:
            frames = np.zeros((0, 160, 160, 3), dtype=np.uint8)
        elapsed = time.time() - started
        assert frames.shape[0] == 0
        assert elapsed < 5.0
    finally:
        os.remove(path)


def test_ensemble10_stack_and_meta():
    from engine.ensemble10 import (
        MetaAmplifier,
        ResTabNetClassifier,
        TABULAR_ENGINE_NAMES,
        engine_weights,
        meta_matrix,
    )

    rng = np.random.RandomState(0)
    labels = (rng.rand(240) > 0.6).astype(np.int32)
    probabilities = rng.rand(240, len(TABULAR_ENGINE_NAMES)).astype(np.float32)
    weights = engine_weights(probabilities, labels)
    assert abs(float(weights.sum()) - 1.0) < 1e-6
    features = meta_matrix(
        probabilities,
        rng.rand(240),
        weights,
        np.asarray([0, 120, 240], dtype=np.int64),
    )
    assert features.shape == (
        240,
        len(TABULAR_ENGINE_NAMES) + 11 + len(TABULAR_ENGINE_NAMES) + 2,
    )
    amplifier = MetaAmplifier(threads=1).fit(features, labels)
    blended = amplifier.predict_proba(features)[:, 1]
    assert blended.shape == (240,)
    assert float(blended.min()) >= 0.0 and float(blended.max()) <= 1.0
    net = ResTabNetClassifier(epochs=1, threads=1).fit(features, labels)
    assert net.predict_proba(features).shape == (240, 2)
