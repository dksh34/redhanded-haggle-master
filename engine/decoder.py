"""Numba-compiled hysteresis Viterbi decoder."""

import numpy as np
from numba import njit

NEG_INF = -1.0e9


@njit(cache=True)
def viterbi_decode(
    probabilities,
    high_thresh,
    low_thresh,
    switch_cost,
    min_len,
    duration,
):
    """Binary Viterbi with entry/exit hysteresis and a switch cost.

    State 1 can only be entered above ``high_thresh`` and is kept only while
    the probability stays above ``low_thresh``.  Runs shorter than ``min_len``
    are discarded.
    """
    steps = probabilities.shape[0]
    if steps == 0:
        return np.zeros((0, 2), dtype=np.float64)

    dp = np.full((steps, 2), NEG_INF, dtype=np.float64)
    back = np.zeros((steps, 2), dtype=np.int32)

    first = min(max(probabilities[0], 1e-6), 1.0 - 1e-6)
    emission = np.log(first) - np.log(1.0 - first)
    dp[0, 0] = 0.0
    if probabilities[0] >= high_thresh:
        dp[0, 1] = emission - switch_cost

    for index in range(1, steps):
        value = min(max(probabilities[index], 1e-6), 1.0 - 1e-6)
        emission = np.log(value) - np.log(1.0 - value)

        if dp[index - 1, 1] - switch_cost > dp[index - 1, 0]:
            dp[index, 0] = dp[index - 1, 1] - switch_cost
            back[index, 0] = 1
        else:
            dp[index, 0] = dp[index - 1, 0]
            back[index, 0] = 0

        best = NEG_INF
        origin = 1
        if probabilities[index] >= low_thresh:
            stay = dp[index - 1, 1] + emission
            if stay > best:
                best = stay
                origin = 1
        if probabilities[index] >= high_thresh:
            switch = dp[index - 1, 0] + emission - switch_cost
            if switch > best:
                best = switch
                origin = 0
        dp[index, 1] = best
        back[index, 1] = origin

    state = 1 if dp[steps - 1, 1] > dp[steps - 1, 0] else 0
    mask = np.zeros(steps, dtype=np.bool_)
    for index in range(steps - 1, -1, -1):
        mask[index] = state == 1
        state = back[index, state]

    count = 0
    index = 0
    while index < steps:
        if not mask[index]:
            index += 1
            continue
        end = index
        while end < steps and mask[end]:
            end += 1
        if end - index >= min_len:
            count += 1
        index = end

    segments = np.zeros((count, 2), dtype=np.float64)
    found = 0
    index = 0
    while index < steps:
        if not mask[index]:
            index += 1
            continue
        end = index
        while end < steps and mask[end]:
            end += 1
        if end - index >= min_len:
            start = min(float(index), float(duration))
            stop = min(float(end), float(duration))
            if stop > start:
                segments[found, 0] = round(start, 3)
                segments[found, 1] = round(stop, 3)
                found += 1
        index = end
    return segments[:found]


@njit(cache=True)
def _score_video(probabilities, high, low, switch_cost, min_len, duration, starts, ends):
    segments = viterbi_decode(
        probabilities, high, low, switch_cost, min_len, duration
    )
    found = 0.0
    predicted_length = 0.0
    for index in range(segments.shape[0]):
        low_edge = segments[index, 0]
        high_edge = segments[index, 1]
        predicted_length += high_edge - low_edge
        for other in range(starts.shape[0]):
            start = max(low_edge, starts[other])
            stop = min(high_edge, ends[other])
            if stop > start:
                found += stop - start
    actual_length = 0.0
    for other in range(starts.shape[0]):
        actual_length += ends[other] - starts[other]
    return found, predicted_length, actual_length


@njit(cache=True)
def score_grid(
    probabilities,
    video_offsets,
    durations,
    truth_starts,
    truth_ends,
    truth_offsets,
    gate_probabilities,
    gate_grid,
    high_grid,
    low_grid,
    switch_grid,
    minlen_grid,
):
    """Duration-weighted competition F1 for every parameter combination."""
    shape = (
        gate_grid.shape[0],
        high_grid.shape[0],
        low_grid.shape[0],
        switch_grid.shape[0],
        minlen_grid.shape[0],
    )
    scores = np.zeros(shape, dtype=np.float64)
    videos = video_offsets.shape[0] - 1
    for a in range(shape[0]):
        gate_threshold = gate_grid[a]
        for b in range(shape[1]):
            high = high_grid[b]
            for c in range(shape[2]):
                low = low_grid[c]
                # Hysteresis needs a gap: entering must be harder than staying.
                if high < low + 0.05:
                    continue
                for d in range(shape[3]):
                    switch_cost = switch_grid[d]
                    for e in range(shape[4]):
                        min_len = int(minlen_grid[e])
                        found = 0.0
                        predicted_length = 0.0
                        actual_length = 0.0
                        for video in range(videos):
                            start_offset = video_offsets[video]
                            stop_offset = video_offsets[video + 1]
                            starts = truth_starts[
                                truth_offsets[video]:truth_offsets[video + 1]
                            ]
                            ends = truth_ends[
                                truth_offsets[video]:truth_offsets[video + 1]
                            ]
                            if gate_probabilities[video] >= gate_threshold:
                                video_found, video_predicted, video_actual = _score_video(
                                    probabilities[start_offset:stop_offset],
                                    high,
                                    low,
                                    switch_cost,
                                    min_len,
                                    durations[video],
                                    starts,
                                    ends,
                                )
                                found += video_found
                                predicted_length += video_predicted
                                actual_length += video_actual
                            else:
                                for other in range(starts.shape[0]):
                                    actual_length += ends[other] - starts[other]
                        total = actual_length + predicted_length
                        if total <= 0.0:
                            scores[a, b, c, d, e] = 1.0
                        else:
                            scores[a, b, c, d, e] = 2.0 * found / total
    return scores


def decode_segments(probabilities, params, duration):
    """Python wrapper: parameters are ``(high, low, switch_cost, min_len)``."""
    array = np.ascontiguousarray(np.asarray(probabilities, dtype=np.float64))
    if array.shape[0] == 0:
        return []
    high, low, switch_cost, min_len = params
    segments = viterbi_decode(
        array,
        float(high),
        float(low),
        float(switch_cost),
        int(min_len),
        float(duration),
    )
    return [[float(start), float(end)] for start, end in segments]


def to_segments(segments):
    return [[float(start), float(end)] for start, end in segments]
