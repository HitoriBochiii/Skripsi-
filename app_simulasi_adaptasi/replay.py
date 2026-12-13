"""Pembacaan subset dan metrik yang juga dipakai oleh antarmuka."""
import pandas as pd


def participant_metrics(y, prob, predicted):
    positive = y == 1
    p = int(positive.sum())
    n = len(y) - p
    auc = (prob.rank()[positive].sum() - p * (p + 1) / 2) / (p * n) if p and n else float("nan")
    return {"auc": auc, "correct": int(predicted.eq(y).sum()),
            "prob_nonoverload": prob[~positive].mean(), "prob_overload": prob[positive].mean()}


def comparison(ep, pred, track, scheme, point):
    """Pertahankan semua soal dan kosongkan hasil adaptasi di luar himpunan uji."""
    by_track = pred[pred.track.eq(track)]
    keys = ["code", "episode_id"]
    cols = ["prob", "threshold", "predicted"]
    frame = ep.merge(by_track.loc[by_track.scheme.eq("base"), keys + cols], on=keys, validate="1:1")
    new = by_track[by_track.scheme.eq(scheme) & by_track.point.eq(point)]
    return frame.merge(new[keys + cols], on=keys, how="left", validate="1:1",
                       suffixes=("_base", "_new")).sort_values(["code", "order_rank"])


def load_tables(folder):
    return tuple(pd.read_csv(folder / name)
                 for name in ("episodes.csv", "predictions.csv", "windows_base.csv", "summary.csv"))

