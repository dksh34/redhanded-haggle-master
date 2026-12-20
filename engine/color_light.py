"""App-agnostic behavioral and color/light frame features."""

import cv2
import numpy

CONTEXT_BASE = ("motion", "spatial_sparsity", "center_border_ratio")
CONTEXT_DELTA = ("lab_l_mean", "saturation_mean", "saturation_std", "burstiness_10s")
CONTEXT_WINDOWS = (5, 15, 30)


def _rolling_mean(values, window):
    values = numpy.asarray(values, dtype=numpy.float64)
    count = values.shape[0]
    if count == 0:
        return numpy.zeros(0, dtype=numpy.float64)
    cumulative = numpy.concatenate([[0.0], numpy.cumsum(values)])
    index = numpy.arange(count)
    start = numpy.maximum(0, index - window + 1)
    lengths = (index - start + 1).astype(numpy.float64)
    sums = cumulative[index + 1] - cumulative[start]
    return sums / lengths


def _rolling_std(values, window):
    values = numpy.asarray(values, dtype=numpy.float64)
    count = values.shape[0]
    if count == 0:
        return numpy.zeros(0, dtype=numpy.float64)
    mean = _rolling_mean(values, window)
    squared = _rolling_mean(values * values, window)
    return numpy.sqrt(numpy.maximum(squared - mean * mean, 0.0))


def frame_features(rgb_frames):
    rows = []
    previous_hsv = None
    previous_gray = None
    for rgb in rgb_frames:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        luminance = lab[:, :, 0].astype(numpy.float32)
        saturation = hsv[:, :, 1].astype(numpy.float32)
        hue = hsv[:, :, 0].astype(numpy.float32)
        height, width = gray.shape

        if previous_gray is None:
            motion = 0.0
            moderate = 0.0
            wild = 0.0
            sparsity = 0.0
            center_border_ratio = 1.0
            histogram_distance = 0.0
        else:
            delta = cv2.absdiff(gray, previous_gray)
            magnitude = delta.astype(numpy.float32)
            motion = float(magnitude.mean()) / 255.0
            moderate_mask = magnitude > 10
            wild_mask = magnitude > 35
            moderate = float(moderate_mask.mean())
            wild = float(wild_mask.mean())
            sparsity = wild / max(moderate, 1e-6)

            cy0 = int(height * 0.20)
            cy1 = int(height * 0.80)
            cx0 = int(width * 0.20)
            cx1 = int(width * 0.80)
            center = magnitude[cy0:cy1, cx0:cx1].mean() / 255.0
            border_mask = numpy.ones((height, width), dtype=bool)
            border_mask[cy0:cy1, cx0:cx1] = False
            border = magnitude[border_mask].mean() / 255.0
            center_border_ratio = float(center / max(border, 1e-6))

            hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
            previous_hist = cv2.calcHist(
                [previous_hsv], [0, 1], None, [30, 32], [0, 180, 0, 256]
            )
            cv2.normalize(hist, hist)
            cv2.normalize(previous_hist, previous_hist)
            histogram_distance = float(
                1.0 - cv2.compareHist(hist, previous_hist, cv2.HISTCMP_INTERSECT)
            )

        hue_radians = hue / 179.0 * 2.0 * numpy.pi
        hue_variance = float(
            1.0
            - numpy.sqrt(
                numpy.mean(numpy.cos(hue_radians)) ** 2
                + numpy.mean(numpy.sin(hue_radians)) ** 2
            )
        )
        rows.append(
            {
                "motion": motion,
                "spatial_sparsity": sparsity,
                "center_border_ratio": center_border_ratio,
                "lab_l_mean": float(luminance.mean()),
                "lab_l_std": float(luminance.std()),
                "dark_ui_fraction": float((luminance < 45).mean()),
                "bright_screen_fraction": float((luminance > 200).mean()),
                "saturation_mean": float(saturation.mean()),
                "saturation_std": float(saturation.std()),
                "saturation_p90": float(numpy.percentile(saturation, 90)),
                "vibrant_fraction": float((saturation > 120).mean()),
                "circular_hue_variance": hue_variance,
                "hsv_histogram_distance": histogram_distance,
            }
        )
        previous_gray = gray
        previous_hsv = hsv

    matrix = numpy.asarray(
        [[row[key] for key in row] for row in rows],
        dtype=numpy.float32,
    )
    if matrix.shape[0]:
        median = numpy.median(matrix, axis=0)
        matrix = matrix - median

    keys = list(rows[0].keys()) if rows else []
    motion_index = keys.index("motion") if keys else 0
    motion = matrix[:, motion_index] if rows else numpy.zeros(0)
    burst_10 = rolling_burstiness(motion, 10)
    burst_30 = rolling_burstiness(motion, 30)
    static_pause = consecutive_static_pause(motion, motion_threshold=0.01)

    for index, row in enumerate(rows):
        row["burstiness_10s"] = float(burst_10[index])
        row["burstiness_30s"] = float(burst_30[index])
        row["static_pause"] = float(static_pause[index])

    add_temporal_context(rows)
    return rows


def add_temporal_context(rows):
    """Rolling 5 s / 15 s / 30 s context from causal windows.

    Brightness, saturation and their bursts are expressed as within-video
    offsets from their median, so absolute screen levels cannot bias the model.
    """
    if not rows:
        return rows
    for key in CONTEXT_BASE:
        values = numpy.asarray([row[key] for row in rows], dtype=numpy.float64)
        for window in CONTEXT_WINDOWS:
            mean = _rolling_mean(values, window)
            std = _rolling_std(values, window)
            suffix = "%ds" % window
            for index, row in enumerate(rows):
                row["%s_roll%s_mean" % (key, suffix)] = float(mean[index])
                row["%s_roll%s_std" % (key, suffix)] = float(std[index])
    for key in CONTEXT_DELTA:
        values = numpy.asarray([row[key] for row in rows], dtype=numpy.float64)
        delta = values - numpy.median(values)
        for index, row in enumerate(rows):
            row["%s_delta" % key] = float(delta[index])
        for window in CONTEXT_WINDOWS:
            mean = _rolling_mean(delta, window)
            std = _rolling_std(delta, window)
            suffix = "%ds" % window
            for index, row in enumerate(rows):
                row["%s_delta_roll%s_mean" % (key, suffix)] = float(mean[index])
                row["%s_delta_roll%s_std" % (key, suffix)] = float(std[index])
    return rows


def rolling_burstiness(values, window):
    result = numpy.zeros(len(values), dtype=numpy.float32)
    for index in range(len(values)):
        start = max(0, index - window + 1)
        segment = values[start:index + 1]
        mean = float(numpy.mean(segment))
        variance = float(numpy.var(segment))
        result[index] = variance / max(mean, 1e-6)
    return result


def consecutive_static_pause(values, motion_threshold):
    result = numpy.zeros(len(values), dtype=numpy.float32)
    for index in range(len(values)):
        if values[index] <= motion_threshold:
            result[index] = result[index - 1] + 1.0 if index else 1.0
    return result
