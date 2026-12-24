# Clothing recognition under occlusion

[Live demo](https://haseeb-deep-learning-lab.haseeb-tariq7669.workers.dev/#fashion) · [Staging](https://haseeb-deep-learning-lab-staging.haseeb-tariq7669.workers.dev/#fashion) · [All experiments](https://github.com/HaseebFASTian/deep-learning-lab)

The two CNNs share an architecture. One sees clean training images and the other also sees randomly masked examples. To compare them fairly, the same rectangles cover the same 10,000 test images for all four classifiers.

| Classifier | Clean | 10% | 20% | 30% | 40% |
|---|---:|---:|---:|---:|---:|
| Masked CNN | 91.20% | 89.91% | 89.07% | 88.00% | 86.26% |
| Clean CNN | 91.36% | 81.07% | 66.83% | 56.05% | 46.49% |
| MLP | 87.55% | 80.91% | 68.99% | 62.10% | 54.05% |
| Linear | 84.12% | 78.04% | 67.16% | 61.22% | 55.64% |

At the nominal 40% setting, the masked CNN gets 3,977 more labels right than the clean CNN. Coverage is rounded to whole-pixel rectangles. [Recorded counts](Results/accuracy.csv) · [Per-class results](Results/class_metrics.csv)

![Accuracy with increasing mask area](Results/figures/accuracy_by_mask.png)

## Run locally

Use Python 3.12 in a fresh virtual environment. Run from the directory containing this README.

```sh
python -m pip install -r requirements.txt
python fetch_dataset.py
python run_project.py --check-only
python photo.py predict --model masked_cnn --index 4 --plot shirt.png
python run_project.py --evaluate --device cpu
```

The downloader verifies [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) checksums. If you already have the four gzip files, point `FASHION_DATA` to their directory. Index 4 is a shirt. The saved masked CNN gives it a 98.04% model score.

## Train and try your own picture

```sh
python run_project.py --model masked_cnn --epochs 10 --device auto
python photo.py predict --image my_shirt.png --model masked_cnn
```

Omit `--model` on the training command to run all four classifiers. The split is 50,000 training and 10,000 validation images, followed by the official test set. Each new run has its own directory. Use `photo.py --help` for single-photo fine-tuning and custom checkpoints. The models see 28 × 28 grayscale inputs. A color photograph with background clutter can be far outside their training distribution.

This four-model CPU run is a separate reproduction of the [original three-model project](../project/README.md). For a custom network, register its factory in [custom_models.py](../project/Code/custom_models.py), then run `python ../project/Code/train_custom.py --model linear --epochs 1 --output ../runs/my-linear` with a fresh output path. The extension uses the original project's data directory.

## Project context

This extends Aaraiz Masood’s ECE 466 project. AI tools assisted with model implementation, training workflows, evaluation, plots, testing and documentation.
