# Missing-View Benchmark: Fusion Strategies and Modality Dropout on Fashion-MNIST

A small, reproducible PyTorch study with two parts:

1. **Project 1** — split every image into two views, build three fusion models, and measure how accuracy falls when one view goes missing at test time.
2. **Project 2** — retrain the same three models with **modality dropout** (one view hidden 30% of the time during training) and compare at 50% missing.

Everything runs on a CPU in minutes per model. No pretrained weights, no GPUs, no external data beyond Fashion-MNIST.

---

## 1. The question

Multimodal models usually assume every input is present. In practice a sensor fails, a report is missing, a camera is blocked.

Before designing a fix, I wanted a clean measurement:

> If every image is made of two views, and one view is silently missing, how much accuracy do three common fusion strategies lose — and does training with missing views help?

Fashion-MNIST gives me 28×28 greyscale clothing images and their labels, so I can create "views" and "missing views" without downloading anything.

## 2. How the two views are made

I cut each 28×28 image into two halves, one on top of the other:

| View | Rows kept | Shape |
|---|---|---|
| Top view | 0 to 13 | 14 × 28 |
| Bottom view | 14 to 27 | 14 × 28 |

No row is lost and no row is used twice. [`halves.png`](halves.png) shows one image and its two halves.

The two views are **not independent**: the top half of a shoe and its bottom half belong to the same shoe. This is a deliberate simplification, and it is why absolute accuracy here is lower than a full CNN on Fashion-MNIST.

## 3. The three fusion models

All three take `(top, bottom)` and return 10 class scores. All three are plain multilayer perceptrons.

| Model | How it combines the views | Weights |
|---|---|---|
| **Early** | Stack the two halves back into a 28×28 image, then one classifier. | 101,770 |
| **Late** | One small model per half; each gives 10 scores; the two score vectors are averaged. | 103,188 |
| **Intermediate** | One small model per half; each turns its half into 128 features; the 256 features are concatenated; a final layer classifies them. | 136,202 |

Code: [`models.py`](models.py).

## 4. How views go missing

- **Training:** both views always present (Project 1). This is the point — the model never practices with a missing view, so test-time missingness is genuinely unseen.
- **Testing:** for each test image, with probability `missing_rate`, one view is chosen at random (top or bottom, 50/50) and every pixel in it is set to **zero**. Rates tested: 0, 25, 50, 75, 100%.

Zero is a value the model can actually receive, and it means "black", not "flag this as missing". The model is never told which view is missing. That is the realistic and the hard version.

The test-time random generator is seeded with the run's seed, so **all three models are corrupted on exactly the same images**. Differences between models are therefore differences between models, not differences between test sets.

## 5. Setup, identical for every run

| Setting | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epochs | 3 |
| Batch size | 128 |
| Seeds | 0, 1, 2 |
| Train / test images | 60,000 / 10,000 |
| Hardware | CPU only |

Every number below is the **mean of 3 seeds**, with the standard deviation across seeds. Reported in percent.

## 6. Project 1 — no dropout in training

![Accuracy vs missing rate](accuracy_vs_missing.png)

| Missing | Early | Late | Intermediate |
|---|---|---|---|
| 0% | 85.05 ± 0.54 | 85.61 ± 0.06 | 86.44 ± 0.19 |
| 25% | 73.17 ± 0.25 | 75.64 ± 0.20 | 78.88 ± 0.30 |
| 50% | 61.27 ± 0.37 | 65.57 ± 0.24 | 71.36 ± 0.18 |
| 75% | 48.75 ± 0.72 | 55.09 ± 0.59 | 63.53 ± 0.45 |
| 100% | 36.80 ± 1.38 | 44.72 ± 0.89 | 55.58 ± 1.07 |

Exact values: [`results.json`](results.json). Reproduce with `python run_experiment.py`.

What I see:

- All three models are close when both views are present (85.1 – 86.4%). The extra depth of the intermediate model buys about **1.4 points**.
- The gap grows as views disappear. At 100% missing, intermediate beats early by **18.8 points**.
- The seeds agree closely (std mostly under 1 point), so these gaps are not seed luck.
- Early fusion degrades fastest. It is the only model forced to learn one classifier over a 784-number input that sometimes has half its input zeroed, with no structure telling it which half.

## 7. Project 2 — modality dropout during training

One change only: during training, each image loses one view with probability **30%** (top or bottom, 50/50, chosen at random every batch). Everything else is identical — same models, seeds, epochs, learning rate, test corruption.

This is the same idea as standard dropout, applied to whole views instead of individual units: make the model work without any single input, so it cannot become over-reliant on one.

![Before and after at 50% missing](comparison_at_50.png)

Comparing all missing rates, before (Project 1) and after (Project 2):

| Missing | Early | Late | Intermediate |
|---|---|---|---|
| 0% | 85.05 → 84.83 | 85.61 → 85.10 | 86.44 → 85.27 |
| 25% | 73.17 → 82.66 | 75.64 → 82.79 | 78.88 → 83.12 |
| **50%** | **61.27 → 80.56** | **65.57 → 80.62** | **71.36 → 80.95** |
| 75% | 48.75 → 78.25 | 55.09 → 78.26 | 63.53 → 78.67 |
| 100% | 36.80 → 76.06 | 44.72 → 76.20 | 55.58 → 76.60 |

Exact values: [`results_dropout.json`](results_dropout.json). Reproduce with `python run_experiment_dropout.py`.

What I see:

- At 50% missing, every model gains a lot: **+19.3** points (early), **+15.1** (late), **+9.6** (intermediate).
- The gain is largest for the weakest model and smallest for the strongest. After dropout, all three land within **0.4 points** of each other at every rate. Dropout removes the advantage of the fancier fusion design under missingness, at least at this scale.
- The curves become almost flat from 25% to 100% missing. Once the model has learned to work from one view, losing the other view in more images costs it very little.
- The cost when nothing is missing is small but real: **−0.2 to −1.2 points** at 0%. Nothing is free.
- Dropout at 30% does not mean the model sees one view only 30% of the time — it means 30% of *images* lose one view, so each view is absent in about 15% of images. A higher rate would likely trade more clean accuracy for more robustness; I did not tune it.

## 8. What this project does NOT show

Stated plainly, because a small study should not be oversold:

- **3 epochs is short.** These models are undertrained; a full CNN reaches ~93% on Fashion-MNIST with both views present. The comparison is fair (all models get identical treatment) but absolute numbers are low.
- **Top and bottom halves are strongly correlated.** They are not two independent sensors. Missing half an image is easier than missing a whole modality like audio or a lab report.
- **One dropout rate, one dataset, one architecture family.** I chose 30% before running, and I did not search over rates. A different rate could do better.
- **MLPs only.** A convolutional encoder per view would likely be a stronger and more realistic baseline.
- **Zero is both "black pixel" and "missing"** to the model. It cannot distinguish the two, which is a known limitation of zero-filling.

## 9. How to run it

```bash
# 1. Create and activate a virtual environment (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install CPU-only PyTorch and the plotting library
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu

# 3. Project 1: train 3 models x 3 seeds, save results.json  (~15 min on CPU)
python run_experiment.py

# 4. Chart for Project 1
python plot_results.py

# 5. Project 2: same, with 30% modality dropout, saves results_dropout.json
python run_experiment_dropout.py

# 6. Before/after chart at 50% missing
python plot_comparison.py
```

Fashion-MNIST (~30 MB) downloads automatically into `data/` on the first run.

## 10. Files

| File | What it does |
|---|---|
| `train.py` | Splits views, builds the data loaders, one training epoch (with optional modality dropout), and evaluation at a given missing rate. |
| `models.py` | The three fusion models. |
| `run_experiment.py` | Project 1: 3 models × 3 seeds, writes `results.json`. |
| `run_experiment_dropout.py` | Project 2: same, with 30% modality dropout, writes `results_dropout.json`. |
| `plot_results.py` | Project 1 chart, from `results.json`. |
| `plot_comparison.py` | Before/after chart at 50% missing, from both result files. |
| `results.json`, `results_dropout.json` | Every seed's accuracy, not just the means. |
| `halves.png` | One image and its two views. |
| `accuracy_vs_missing.png`, `comparison_at_50.png` | The two charts. |
| `check.py`, `look_at_data.py`, `split_views.py`, `test_models.py`, `test_train.py`, `check_batches.py`, `quick_run.py` | Small learning scripts I wrote while building this, kept for transparency. They are not needed to reproduce the results. |

## 11. Environment

Python 3.13.7 · torch 2.15.0 · torchvision 0.29.2 · matplotlib 3.11.2 · CPU only (no CUDA).
