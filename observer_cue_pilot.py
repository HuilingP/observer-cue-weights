"""Exploratory held-out-video analysis of Ortega et al., Experiment 3."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr


def read_cohort(directory, stride, include_disagreement=False):
    files = {}
    for path in directory.glob("*.csv"):
        cue, _, video, dimension = path.stem.split("_")
        files[video, dimension, cue] = pd.read_csv(path)
    videos = sorted({key[0] for key in files})
    dimensions = ("valence", "arousal")
    frames = [
        files[video, dimension, cue]
        for video in videos
        for dimension in dimensions
        for cue in ("character", "context", "ground")
    ]
    observers = sorted(set.intersection(*(set(frame.columns) for frame in frames)) - {"0131oak"})
    assert len(videos) == 12 and len(observers) > 2
    clips = []
    for video in videos:
        scores = []
        for dimension in dimensions:
            person, scene, combined = (
                files[video, dimension, cue][observers].to_numpy().T
                for cue in ("character", "context", "ground")
            )
            assert person.shape == scene.shape == combined.shape
            assert np.isfinite([person, scene, combined]).all()

            def disagreement_without_observer(ratings):
                count = len(observers) - 1
                mean = (ratings.sum(axis=0) - ratings) / count
                return np.maximum(
                    ((ratings**2).sum(axis=0) - ratings**2) / count - mean**2, 0
                )

            person_variance = disagreement_without_observer(person)
            scene_variance = disagreement_without_observer(scene)
            ambiguity = np.log((person_variance + 1e-4) / (scene_variance + 1e-4))
            # Reduce the density of time samples. Every retained point is still
            # paired across the three viewing conditions and all comparisons.
            fields = [person, scene - person, combined - person, ambiguity]
            if include_disagreement:
                fields.extend([person_variance, scene_variance])
            scores.append(np.stack(fields)[:, :, ::stride])
        clips.append(scores)
    return clips


def fit_and_score(clips, dimension, train, test):
    _, difference, target, ambiguity = np.concatenate(
        [clips[index][dimension] for index in train], axis=2
    )
    centered_d = difference - difference.mean(axis=1, keepdims=True)
    centered_y = target - target.mean(axis=1, keepdims=True)
    cross = (centered_d * centered_y).sum(axis=1)
    square = (centered_d**2).sum(axis=1)
    shared = np.clip(cross.sum() / square.sum(), 0, 1)
    weights = np.clip(np.divide(cross, square, out=np.full_like(cross, shared), where=square > 0), 0, 1)

    def loss(prediction):
        residual = target - prediction
        return np.mean((residual - residual.mean(axis=1, keepdims=True)) ** 2)

    dynamic = minimize(
        lambda params: loss(difference * expit(params[0] + params[1] * ambiguity)),
        x0=[0.0, 0.0], bounds=[(-8, 8), (0, 4)], method="L-BFGS-B",
    )
    if not dynamic.success:
        raise RuntimeError(dynamic.message)
    alpha, sensitivity = dynamic.x
    personal_alpha = np.empty(len(weights))
    personal_dynamic = np.empty((len(weights), 2))
    for observer in range(len(weights)):
        def objective(offset, slope=sensitivity):
            residual = target[observer] - difference[observer] * expit(
                offset + slope * ambiguity[observer]
            )
            return np.var(residual)

        personal_alpha[observer] = minimize_scalar(
            objective, bounds=(-8, 8), method="bounded"
        ).x
        fit = minimize(
            lambda params: objective(*params) + 0.01 * (params[1] - sensitivity) ** 2,
            x0=[personal_alpha[observer], sensitivity],
            bounds=[(-8, 8), (0, 4)],
            method="L-BFGS-B",
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        personal_dynamic[observer] = fit.x

    def predictions(delta, reliability):
        return {
            "Equal": delta * 0.5,
            "Shared fixed": delta * shared,
            "Personal fixed": delta * weights[:, None],
            "Swapped fixed": delta * np.roll(weights, 1)[:, None],
            "Shared dynamic": delta * expit(alpha + sensitivity * reliability),
            "Personal dynamic": delta * expit(personal_alpha[:, None] + sensitivity * reliability),
            "Personal slope": delta * expit(
                personal_dynamic[:, :1] + personal_dynamic[:, 1:] * reliability
            ),
        }

    offsets = {
        name: (target - prediction).mean(axis=1, keepdims=True)
        for name, prediction in predictions(difference, ambiguity).items()
    }
    errors = {}
    for index in test:
        _, delta, observed, reliability = clips[index][dimension]
        for name, prediction in predictions(delta, reliability).items():
            squared_error = (observed - prediction - offsets[name]) ** 2
            errors.setdefault(name, []).append(np.sqrt(squared_error.mean(axis=1)))
    return {name: np.stack(values) for name, values in errors.items()}, weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="Cohort CSV directories")
    parser.add_argument("--seed", type=int, default=42, help="Seed for grouping whole clips")
    parser.add_argument("--stride", type=int, default=30, help="Keep one point per this many rows")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    indices = np.random.default_rng(args.seed).permutation(12)
    for directory in args.directories:
        clips = read_cohort(directory, args.stride)
        for dimension, label in enumerate(("valence", "arousal")):
            results = {}
            for test in indices.reshape(3, 4):
                train = np.setdiff1d(indices, test)
                errors, weights = fit_and_score(clips, dimension, train, test)
                for name, values in errors.items():
                    results.setdefault(name, []).append(values)
            print(f"{directory.name} {label}, observers={len(weights)}, clips={len(clips)}")
            pooled = {name: np.concatenate(values) for name, values in results.items()}
            for name, values in pooled.items():
                print(f"  {name:16s} mean clip-observer RMSE={values.mean():.5f}")
            improvement = pooled["Shared fixed"] - pooled["Personal fixed"]
            print(f"  Personal fixed gains on {(improvement.mean(axis=1) > 0).sum()}/12 clips "
                  f"and {(improvement.mean(axis=0) > 0).sum()}/{len(weights)} observers")
            a, b = indices[:6], indices[6:]
            _, left = fit_and_score(clips, dimension, a, b)
            _, right = fit_and_score(clips, dimension, b, a)
            print(f"  Disjoint six-clip personal weight Spearman rho={spearmanr(left, right).statistic:.3f}")
            print(f"  Median context weight by half: {np.median(left):.3f}, {np.median(right):.3f}")


if __name__ == "__main__":
    main()
