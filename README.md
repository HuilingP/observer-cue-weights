# When do personal cue weights help?

An exploratory reanalysis of Experiment 3 from [Ortega, Murai & Whitney](https://doi.org/10.1038/s41467-025-67466-1). These scripts predict a viewer's full-scene rating given their character-only and context-only ratings. They do not process video pixels.

## Reproduce the analysis

Download both CSV folders under `data/experiment 3` from [OSF](https://osf.io/mrtv5/). Keep the original filenames (including Exp2). Each folder should contain 72 files covering 12 clips, three views and two dimensions. The loader intersects observer columns across files and applies the exclusion in the authors' notebook.

Tested with Python 3.9.6. From the repository root, with the downloaded folders in data/online and data/lab, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python observer_cue_conflict.py data/online data/lab
python observer_cue_pilot.py data/online data/lab
```

Compare with [conflict.txt](conflict.txt) and [pilot.txt](pilot.txt). Only aggregate results are included.

### With uv

[uv](https://docs.astral.sh/uv/) can do the same setup. It downloads Python 3.9 if it is missing, and there is no environment to activate.

```sh
uv venv --python 3.9
uv pip install -r requirements.txt
uv run python observer_cue_conflict.py data/online data/lab
uv run python observer_cue_pilot.py data/online data/lab
```

## Reading the output

- Keep every 30th row. Each fold holds out four whole clips. Seed 42 with thresholds (0.67, 0.5, 2) is the main comparison. Four further runs vary split or thresholds on the same clips.
- Within each training fold, regress full minus character on context minus character with per-viewer intercepts. Constrain slopes to [0,1]. Compare the viewer's slope, a pooled slope and a uniformly sampled other viewer's slope. The conflict script averages donor squared errors analytically before taking the root.
- High conflict means a large absolute cue gap. Clear conflict also requires both leave-one-viewer-out variances to fall at or below their respective training medians and their ratio (after adding 0.0001 to each) to lie between 0.5 and 2.
- Gains are relative reductions in pooled RMSE against shared and donor respectively. The pilot instead averages individual clip-viewer RMSEs and includes a swap comparison and a split-half rank check. These summaries use different aggregation rules.
- Time points are correlated. Split changes are sensitivity checks on twelve clips. No confidence intervals or causal effects are implied.
