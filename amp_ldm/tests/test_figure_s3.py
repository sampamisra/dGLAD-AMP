"""Check Figure S3 from aggregate test results. Run with Python 3."""

import json
from math import sqrt
from pathlib import Path


def correlation(moments):
    # Centered sums of squares and cross-products, with average ranks for ties.
    xx, yy, xy = moments
    return xy / sqrt(xx * yy)


def metrics(data):
    # Each descending score group contains positive and negative label counts.
    groups = data["score_groups"]
    positives, negatives = map(sum, zip(*groups))
    assert positives + negatives == 2227
    tp = fp = 0
    area = ap = 0.0
    for i, (pos, neg) in enumerate(groups, 1):
        area += (tp + pos / 2) * neg
        tp += pos
        fp += neg
        ap += pos * tp / (tp + fp)
        if i == data["positive_groups"]:  # ensemble score >= 0.5
            a, b, c, d = tp, fp, positives - tp, negatives - fp

    n = data["n"]
    assert n == 345
    return {
        "AUROC": area / (positives * negatives),
        "AUPRC": ap / positives,  # average precision
        "Accuracy": (a + d) / (positives + negatives),
        "Sensitivity": a / positives,
        "F1": 2 * a / (2 * a + b + c),
        "MCC": (a * d - b * c) / sqrt((a + b) * positives * negatives * (c + d)),
        "R2": 1 - data["squared_error"] / data["centered"][0],
        "RMSE": sqrt(data["squared_error"] / n),
        "MAE": data["absolute_error"] / n,
        "Pearson": correlation(data["centered"]),
        "Spearman": correlation(data["rank_centered"]),
    }


def test_figure_s3():
    data = json.loads(Path(__file__).with_name("s3_summary.json").read_text())
    actual = metrics(data)
    expected = {
        "AUROC": 0.9426, "AUPRC": 0.9540, "Accuracy": 0.8868,
        "Sensitivity": 0.8438, "F1": 0.8818, "MCC": 0.7766,
        "R2": 0.4532, "RMSE": 0.5320, "MAE": 0.4158,
        "Pearson": 0.6736, "Spearman": 0.6840,
    }
    for name, value in actual.items():
        print(f"{name:12} {value:.4f}")
    assert {k: round(v, 4) for k, v in actual.items()} == expected


if __name__ == "__main__":
    test_figure_s3()
