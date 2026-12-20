"""Haggle competition metric implementation."""


def overlap(a, b):
    found = 0.0
    for start_a, end_a in a:
        for start_b, end_b in b:
            found += max(
                0.0,
                min(float(end_a), float(end_b))
                - max(float(start_a), float(start_b)),
            )
    return found


def competition_f1(actual, predicted):
    """Compute duration-weighted continuous F1 over all videos."""
    found = overlap(actual, predicted)
    actual_length = overlap(actual, actual)
    predicted_length = overlap(predicted, predicted)
    total = actual_length + predicted_length
    if total <= 0.0:
        return 1.0
    return 2.0 * found / total
