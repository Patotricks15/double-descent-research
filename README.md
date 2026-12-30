# Double Descent with Random Fourier Features

An independent, exploratory research pilot using public data. Results are specific to the setup below and are not general conclusions.

## Research question

Does test error peak near the interpolation threshold and decrease afterwards?

## Method

Use Fashion-MNIST classes 0 and 6, with 256 training and 600 test examples. Fit minimum-norm least squares on nested random cosine features with widths from 16 to 512. Compare unmodified labels with approximately 10% of training labels flipped, over three seeds; test labels are never changed.

**Public data:** [Fashion-MNIST](https://huggingface.co/datasets/zalando-datasets/fashion_mnist). Consult the original licenses before reuse.

## Results

Without label noise, median test MSE is **1.060** at width 128, **274.774** at width 256 and **1.683** at width 512. With label noise it is **1.480**, **455.440** and **2.615**, respectively. The figure shows medians and min–max ranges across the three seeds.

![Study results](results/19-double-descent/figure.png)

[Full numerical results](results/19-double-descent/summary.json)

## Expanded study

We extend the random-feature experiment to Fashion-MNIST pairs **0 vs 6** and **5 vs 7**, training sizes **128, 256 and 512**, and five sampling/feature seeds. Each training set is class-balanced; smaller sets are nested within larger ones for the same pair and seed. The test set contains the same 1,000 balanced held-out images for a given class pair across seeds. Training samples and feature projections vary with the seed.

For each setting, use 11 nested random cosine feature widths between 0.25 and 2 times the training size. Compare clean labels with approximately 10% randomly flipped **training** labels; the test labels remain unchanged. Fit either the minimum-norm solution or ridge regression with `alpha=0.0001` or `0.01`. Features are scaled by `sqrt(2/width)` and the ridge objective is the **sum** of squared residuals plus `alpha * ||weights||²`, without an intercept. Solutions are computed by SVD, with relative singular-value cutoff `1e-10` for the minimum-norm solution. This produced **1,980 measured conditions**; raw aggregate metrics and matrix spectra are recorded per run.

| Class pair | Training size | Label flips | Ridge alpha | Median test MSE at width / n = 0.5 / 1 / 2 |
|---|---:|---:|---:|---:|
| 0 vs 6 | 256 | 0% | 0 | 1.018 / 492.504 / 1.600 |
| 0 vs 6 | 256 | 10% | 0 | 1.396 / 381.367 / 2.198 |
| 0 vs 6 | 256 | 10% | 0.01 | 0.707 / 0.673 / 0.650 |
| 5 vs 7 | 256 | 0% | 0 | 0.645 / 614.028 / 0.992 |
| 5 vs 7 | 256 | 10% | 0 | 1.036 / 756.311 / 2.353 |
| 5 vs 7 | 256 | 10% | 0.01 | 0.469 / 0.458 / 0.434 |

Values are medians over five seeds; bands in the figures show the minimum–maximum range, **not confidence intervals**. At the square interpolation point, the minimum-norm fits have very large, variable MSE and high condition numbers. With 10% flips and n=256, median condition numbers at width 256 were approximately **100,828** and **331,631** for the two pairs; median test accuracies were **0.500** and **0.514**. Increasing width beyond the peak reduces MSE in these examples, while ridge greatly reduces the peak. Label noise does not increase the peak in every comparison; for example, the median peak for 0 vs 6 is lower with flips than without them.

![Ridge and interpolation](results/expanded/ridge-and-interpolation.png)
![Training-label noise](results/expanded/noise-and-interpolation.png)
![Spectral conditioning](results/expanded/spectral-conditioning.png)
![Classification accuracy](results/expanded/classification-accuracy.png)

[Run configuration and per-seed observations](results/expanded/)

The right-hand decrease after the interpolation peak is visible, but the plotted grid does not establish a first classical descent in every condition. This is one image dataset, two binary tasks and one random-feature family, not a deep neural-network training study. Samples and test sets overlap across seeds; five seeds and their ranges do not quantify dataset-wide uncertainty. Very large peaks are sensitive to small singular values, SVD precision and the `rcond` cutoff. Ridge values depend on the stated feature scaling and sum-of-squares convention; they were not selected on an independent validation set. Test MSE is unbounded, whereas classification accuracy only uses the sign, so these metrics need not move together. Results do not establish that overparameterization or a particular ridge penalty is generally optimal.

### Reproduce the expanded study

```bash
python download_data.py
python -m unittest -v
python expanded_study.py --output reproductions/expanded --threads 3
```

Default seeds are 2026–2030. Each class-pair/training-size/seed run is checkpointed atomically; resume with the identical command plus `--resume`. Existing output is not overwritten without a matching resume configuration. Data hashes and numerical settings are recorded in [the run configuration](results/expanded/run-config.json).

## Pilot limitations

The images are shared across seeds; only features and label flips vary. The interpolation peak is sensitive to numerical conditioning and does not imply the same behavior in every network or dataset. The range is not a confidence interval.

## Reproduce the pilot

Use Python 3.12 and a CPU environment. Data files and model weights are not included. The downloader validates SHA-256 checksums; if an upstream file changes, it fails rather than silently accepting different data.

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m unittest -v
```

Re-run into a new output directory; existing results are never overwritten:

```bash
python study.py --output reproductions
```

Default seed: 2026; 3 CPU threads. The JSON file records the measured conditions. Minor numerical differences across hardware or dependency versions are possible.

## Reference

[Belkin et al., Reconciling Modern Machine-Learning Practice and the Classical Bias–Variance Trade-Off](https://arxiv.org/abs/1812.11118), 2019.
