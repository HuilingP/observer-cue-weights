"""Leave-one-clip-out checks: better predictors, a same-weight control and a weight-only test."""

import argparse
import csv
from pathlib import Path

import numpy as np

from observer_cue_pilot import read_cohort

SHARED = np.inf  # everybody gets the pooled slopes
PERSONAL = 1e-9  # everybody gets their own slopes
SHRINKAGE = (0.03, 0.1, 0.3, 1, 3, 10, SHARED)
WEIGHTS = np.linspace(0, 1, 51)


def others_mean(ratings):
    return (ratings.sum(axis=0) - ratings) / (len(ratings) - 1)


def moments(features, outcome):
    """Per-viewer sums that are enough to fit and score a linear model on one clip."""
    x = np.stack([np.ones_like(outcome), *features])
    return (
        np.einsum("pvt,qvt->vpq", x, x),
        np.einsum("pvt,vt->vp", x, outcome),
        (outcome**2).sum(axis=1),
    )


def total(clips, chosen):
    return [sum(clips[index][part] for index in chosen) for part in range(3)]


def fit(clips, train, shrinkage):
    """Fit a personal offset and slopes that are pulled toward the pooled slopes."""
    xx, xy, _ = total(clips, train)
    n = xx[:, 0, 0, None]
    mean_x, mean_y = xx[:, 0, 1:] / n, xy[:, :1] / n
    square = xx[:, 1:, 1:] - n[:, :, None] * mean_x[:, :, None] * mean_x[:, None, :]
    cross = xy[:, 1:] - n * mean_x * mean_y
    pooled = np.linalg.solve(square.sum(axis=0), cross.sum(axis=0))
    if np.isinf(shrinkage):
        slopes = np.tile(pooled, (len(xx), 1))
    else:
        prior = shrinkage * square.mean(axis=0)
        slopes = np.linalg.solve(square + prior, (cross + prior @ pooled)[:, :, None])[:, :, 0]
    if slopes.shape[1] == 1:
        slopes = np.clip(slopes, 0, 1)  # a single slope is a cue weight
    return np.hstack([mean_y - (slopes * mean_x).sum(axis=1, keepdims=True), slopes])


def squared_error(clip, coefficients):
    xx, xy, yy = clip
    return (
        yy - 2 * (coefficients * xy).sum(axis=1)
        + np.einsum("vp,vpq,vq->v", coefficients, xx, coefficients)
    )


def held_out_error(clips, shrinkage=None):
    """Clip x viewer squared error. Without a given shrinkage, choose it inside each training set."""
    errors = []
    for test in range(len(clips)):
        train = [index for index in range(len(clips)) if index != test]
        chosen = shrinkage
        if chosen is None:
            chosen = min(SHRINKAGE, key=lambda value: sum(
                squared_error(clips[inner], fit(clips, [i for i in train if i != inner], value)).sum()
                for inner in train
            ))
        errors.append(squared_error(clips[test], fit(clips, train, chosen)))
    return np.stack(errors)


def reduction(better, baseline):
    return 100 * (1 - np.sqrt(better / baseline))


def interval(better, baseline, draws=5000):
    """Resample whole clips and whole viewers. The models are not refitted."""
    rng = np.random.default_rng(0)
    clips, viewers = better.shape
    clip_counts = rng.multinomial(clips, np.full(clips, 1 / clips), draws)
    viewer_counts = rng.multinomial(viewers, np.full(viewers, 1 / viewers), draws)
    sums = [np.einsum("dc,cv,dv->d", clip_counts, e, viewer_counts, optimize=True) for e in (better, baseline)]
    return np.quantile(reduction(*sums), [0.025, 0.975])


def original_gain(cues, combined):
    """Personal weight against the average other viewer's weight, as in the conflict script."""
    clips = [moments([scene - person], y - person) for (person, scene), y in zip(cues, combined)]
    own = donor = 0
    for test in range(len(clips)):
        train = [index for index in range(len(clips)) if index != test]
        weight = fit(clips, train, PERSONAL)[:, 1]
        xx, xy, _ = total(clips, train)
        offset = (xy[:, 0] - weight[:, None] * xx[:, 0, 1]) / xx[:, 0, 0]
        errors = np.stack([
            squared_error(clips[test], np.stack([a, np.full_like(a, w)], axis=1))
            for a, w in zip(offset, weight)
        ])  # donor x recipient
        own += np.trace(errors)
        donor += (errors.sum() - np.trace(errors)) / (len(weight) - 1)
    return reduction(own, donor)


def weight_only_gain(cues, combined):
    """The same comparison with nothing personal in the cues.

    Both cues are the other viewers' mean ratings. Each viewer keeps a personal
    offset and scale under every weight, so only the weight itself can help.
    """
    clips = [
        moments([others_mean(person), others_mean(scene)], y)
        for (person, scene), y in zip(cues, combined)
    ]
    mix = np.stack([1 - WEIGHTS, WEIGHTS], axis=1)
    own = donor = 0
    for test in range(len(clips)):
        train = [index for index in range(len(clips)) if index != test]
        scores = []
        for chosen in (train, [test]):
            xx, xy, yy = total(clips, chosen)
            n, y = xx[:, 0, 0], xy[:, 0]
            x, x_y = (np.einsum("wp,vp->wv", mix, sums) for sums in (xx[:, 0, 1:], xy[:, 1:]))
            x_x = np.einsum("wp,vpq,wq->wv", mix, xx[:, 1:, 1:], mix)
            if chosen is train:
                scale = np.maximum((x_y - x * y / n) / (x_x - x**2 / n), 0)
                offset = (y - scale * x) / n
            scores.append(yy - 2 * offset * y - 2 * scale * x_y + n * offset**2
                          + 2 * offset * scale * x + scale**2 * x_x)
        errors = scores[1][scores[0].argmin(axis=0)]  # donor x recipient
        own += np.trace(errors)
        donor += (errors.sum() - np.trace(errors)) / (len(errors) - 1)
    return reduction(own, donor)


def same_weight_controls(cues, combined, draws):
    """Simulate full-scene ratings from viewers who all use one set of weights.

    Real cue ratings are kept, so viewers still differ in how noisily they rate.
    Real residuals are added back after a shift in time that is the same for everybody.
    """
    person, scene = (np.concatenate([clip[cue] for clip in cues], axis=1) for cue in (0, 1))
    y = np.concatenate(combined, axis=1)
    person_mean, scene_mean = (
        np.concatenate([others_mean(clip[cue]) for clip in cues], axis=1) for cue in (0, 1)
    )
    features = np.stack([scene_mean - person_mean, person - person_mean, scene - scene_mean])
    centered = features - features.mean(axis=2, keepdims=True)
    target = y - person_mean
    centered_target = target - target.mean(axis=1, keepdims=True)
    slopes = np.linalg.lstsq(centered.reshape(3, -1).T, centered_target.ravel(), rcond=None)[0]
    residual = centered_target - np.tensordot(slopes, centered, axes=1)
    prediction = y - residual
    ends = np.cumsum([clip.shape[1] for clip in combined])[:-1]
    rng = np.random.default_rng(0)
    points = y.shape[1]
    for shift in rng.integers(points // 12, points - points // 12, draws):
        yield np.split(prediction + np.roll(residual, shift, axis=1), ends, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="Cohort CSV directories")
    parser.add_argument("--controls", type=int, default=500, help="Same-weight simulations per group")
    parser.add_argument("--csv", type=Path, help="Also save the numbers for plot_checks.py")
    args = parser.parse_args()
    rows = []
    for directory in args.directories:
        cohort = read_cohort(directory, stride=30)
        for dimension, label in enumerate(("valence", "arousal")):
            cues, combined = [], []
            for clip in cohort:
                person, gap, target, _ = clip[dimension]
                cues.append((person, person + gap))
                combined.append(person + target)
            print(f"{directory.name} {label}, observers={len(combined[0])}, clips={len(combined)}")

            one_weight = [moments([s - p], y - p) for (p, s), y in zip(cues, combined)]
            blend = [
                moments([p, s, others_mean(p), others_mean(s)], y) for (p, s), y in zip(cues, combined)
            ]
            others = [
                moments([others_mean(p), others_mean(s)], y) for (p, s), y in zip(cues, combined)
            ]
            points = sum(y.size for y in combined)
            baseline = held_out_error(one_weight, SHARED)
            print(f"  {'Shared weight':24s} RMSE={np.sqrt(baseline.sum() / points):.5f} (reference)")
            shared_blend = held_out_error(blend, SHARED)
            for name, errors, reference in [
                ("Personal weight", held_out_error(one_weight, PERSONAL), baseline),
                ("Others' ratings only", held_out_error(others, SHARED), baseline),
                ("Shared blend", shared_blend, baseline),
                ("Personal blend", held_out_error(blend), baseline),
                ("  over shared blend", held_out_error(blend), shared_blend),
            ]:
                gain = reduction(errors.sum(), reference.sum())
                low, high = interval(errors, reference)
                wins = (errors.sum(axis=1) < reference.sum(axis=1)).sum()
                print(f"  {name:24s} RMSE={np.sqrt(errors.sum() / points):.5f}, "
                      f"gain={gain:+.1f}% [{low:+.1f}, {high:+.1f}], better on {wins}/{len(errors)} clips")
                rows.append([directory.name, label, "prediction", name.strip(), gain, low, high, ""])

            tests = {"Original": original_gain, "Weight only": weight_only_gain}
            simulated = {name: [] for name in tests}
            for control in same_weight_controls(cues, combined, args.controls):
                for name, test in tests.items():
                    simulated[name].append(test(cues, control))
            for name, test in tests.items():
                gain = test(cues, combined)
                values = np.array(simulated[name])
                low, high = np.quantile(values, [0.025, 0.975])
                p = (1 + (values >= gain).sum()) / (1 + len(values))
                print(f"  {name:12s} own vs donor={gain:+.2f}%, "
                      f"same-weight control={values.mean():+.2f}% [{low:+.2f}, {high:+.2f}], p={p:.3f}")
                rows.append([directory.name, label, "control", name, gain, low, high, p])
    if args.csv:
        with args.csv.open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["cohort", "dimension", "analysis", "name", "gain", "low", "high", "p"])
            writer.writerows([[f"{v:.4f}" if isinstance(v, float) else v for v in row] for row in rows])


if __name__ == "__main__":
    main()
