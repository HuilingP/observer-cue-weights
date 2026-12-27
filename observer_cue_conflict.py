"""Compare fixed cue weights on held-out, conflicting and clear ratings."""

import argparse
from pathlib import Path

import numpy as np

from observer_cue_pilot import read_cohort


def compare(clips, dimension, seed, criteria):
    gap_quantile, clarity_quantile, max_variance_ratio = criteria
    order = np.random.default_rng(seed).permutation(len(clips))
    results = {}
    for test in order.reshape(3, 4):
        train = np.setdiff1d(order, test)
        _, gap, target, _, person_var, scene_var = np.concatenate(
            [clips[index][dimension] for index in train], axis=2
        )
        gap_threshold = np.quantile(abs(gap), gap_quantile)
        person_threshold = np.quantile(person_var, clarity_quantile)
        scene_threshold = np.quantile(scene_var, clarity_quantile)

        gap_mean = gap.mean(axis=1, keepdims=True)
        target_mean = target.mean(axis=1, keepdims=True)
        centered_gap = gap - gap_mean
        cross = (centered_gap * (target - target_mean)).sum(axis=1)
        square = (centered_gap**2).sum(axis=1)
        shared = np.clip(cross.sum() / square.sum(), 0, 1)
        own = np.clip(np.divide(cross, square, out=np.full_like(cross, shared), where=square > 0), 0, 1)
        # Average squared errors over every donor, with the recipient's offset
        # recalibrated on their own training clips under each donated weight.
        others_mean = (own.sum() - own) / (len(own) - 1)
        others_second_moment = ((own**2).sum() - own**2) / (len(own) - 1)
        others_variance = np.maximum(others_second_moment - others_mean**2, 0)
        for index in test:
            _, gap, observed, ambiguity, person_var, scene_var = clips[index][dimension]
            conflict = abs(gap) >= gap_threshold
            clear = (person_var <= person_threshold) & (scene_var <= scene_threshold)
            balanced = abs(ambiguity) <= np.log(max_variance_ratio)
            subset = conflict & clear & balanced
            centered_target = observed - target_mean
            centered_gap = gap - gap_mean
            errors = np.stack([
                (centered_target - centered_gap * own[:, None]) ** 2,
                (centered_target - centered_gap * shared) ** 2,
                (centered_target - centered_gap * others_mean[:, None]) ** 2
                + centered_gap**2 * others_variance[:, None],
            ])
            for name, mask in [
                ("clear conflict", subset),
                ("other high conflict", conflict & ~subset),
                ("all", np.ones_like(conflict)),
            ]:
                # Keep clip and observer coverage visible. Main RMSE pools
                # matched observer-time points, using exactly the same mask.
                results.setdefault(name, []).append(((errors * mask).sum(axis=2), mask.sum(axis=1)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    for directory in args.directories:
        clips = read_cohort(directory, stride=30, include_disagreement=True)
        for dimension, label in enumerate(("valence", "arousal")):
            for seed, criteria in [
                (42, (0.67, 0.5, 2)),
                (7, (0.67, 0.5, 2)),
                (123, (0.67, 0.5, 2)),
                (42, (0.75, 0.4, 1.5)),
                (42, (0.60, 0.6, 3)),
            ]:
                print(directory.name, label, seed, criteria)
                results = compare(clips, dimension, seed, criteria)
                total = sum(count.sum() for _, count in results["all"])
                for name, records in results.items():
                    errors, counts = (np.stack(values) for values in zip(*records))
                    n = counts.sum()
                    if n == 0:
                        print(f"  {name}: empty")
                        continue
                    own, shared, donor = np.sqrt(errors.sum(axis=(0, 2)) / n)
                    clip_wins = (errors[:, 0].sum(axis=1) < errors[:, 1].sum(axis=1)).sum()
                    covered = (counts.sum(axis=1) > 0).sum()
                    observers = (counts.sum(axis=0) > 0).sum()
                    print(
                        f"  {name:20s} n={n:6d} ({n / total:.1%}), clips={covered}, observers={observers}, "
                        f"RMSE own/shared/donor={own:.5f}/{shared:.5f}/{donor:.5f}, "
                        f"gains={(shared-own)/shared:+.2%}/{(donor-own)/donor:+.2%}, "
                        f"beats shared on {clip_wins}/{covered} clips"
                    )


if __name__ == "__main__":
    main()
