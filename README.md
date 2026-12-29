# When do personal cue weights help?

An exploratory reanalysis of Experiment 3 from [Ortega, Murai & Whitney](https://doi.org/10.1038/s41467-025-67466-1). These scripts predict a viewer's full-scene rating given their character-only and context-only ratings. They do not process video pixels.

## Findings

When people guess how someone in a video feels, some mostly watch the person. Others mostly watch the scene. If each viewer gets their own number for that, do the predictions get better?

![Prediction gains and same-weight controls for each group](checks.png)

- **Yes, a little.** A personal weight cuts the error by 2.9% for online arousal. In the other three groups it is 0.7% or less.
- **People really are different.** A viewer's own weight beats another viewer's by 2.5% to 6.3%. For simulated viewers who all share the same weights, that number is only 0.5% to 1.0%.
- **But maybe not in what they look at.** Some people may just rate more steadily than others. Testing the weight alone gives a clear answer only for online arousal. With twelve clips, a small difference is easy to miss.
- **Other people's ratings help the most.** Mix a viewer's own character-only and context-only ratings with everyone else's averages, and the error drops by 10.6% to 12.8%. It works in all four groups.

## Reproduce the analysis

Download both CSV folders under `data/experiment 3` from [OSF](https://osf.io/mrtv5/). Keep the original filenames (including Exp2). Each folder should contain 72 files covering 12 clips, three views and two dimensions. The loader intersects observer columns across files and applies the exclusion in the authors' notebook.

Tested with Python 3.9.6. From the repository root, with the downloaded folders in data/online and data/lab, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python observer_cue_conflict.py data/online data/lab
python observer_cue_pilot.py data/online data/lab
python observer_cue_checks.py data/online data/lab --csv checks.csv
python plot_checks.py
```

Compare with [conflict.txt](conflict.txt), [pilot.txt](pilot.txt) and [checks.txt](checks.txt). Only aggregate results are included. The figure can be redrawn from [checks.csv](checks.csv) without the data.

## Reading the output

- Keep every 30th row. Each fold holds out four whole clips. Seed 42 with thresholds (0.67, 0.5, 2) is the main comparison. Four further runs vary split or thresholds on the same clips.
- Within each training fold, regress full minus character on context minus character with per-viewer intercepts. Constrain slopes to [0,1]. Compare the viewer's slope, a pooled slope and a uniformly sampled other viewer's slope. The conflict script averages donor squared errors analytically before taking the root.
- High conflict means a large absolute cue gap. Clear conflict also requires both leave-one-viewer-out variances to fall at or below their respective training medians and their ratio (after adding 0.0001 to each) to lie between 0.5 and 2.
- Gains are relative reductions in pooled RMSE against shared and donor respectively. The pilot instead averages individual clip-viewer RMSEs and includes a swap comparison and a split-half rank check. These summaries use different aggregation rules.
- The checks script holds out one clip at a time, so its results do not depend on a split seed. Slopes in the personal blend are pulled toward the pooled slopes by an amount chosen inside each training set. The blend needs other viewers' cue ratings for the held-out clip, but never anyone's full-scene ratings of it.
- Intervals in checks.txt resample whole clips and whole viewers without refitting the models. Each p is the share of 500 same-weight simulations that reach the real gain, so its smallest possible value is 0.002.
- Time points are correlated. Split changes are sensitivity checks on twelve clips. The conflict and pilot outputs carry no confidence intervals, and no causal effects are implied.
