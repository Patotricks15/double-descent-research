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

## Limitations

The images are shared across seeds; only features and label flips vary. The interpolation peak is sensitive to numerical conditioning and does not imply the same behavior in every network or dataset. The range is not a confidence interval.

## Reproduce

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
