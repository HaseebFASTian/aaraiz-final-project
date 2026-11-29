# Reproduce the Fashion-MNIST masking experiment

The experiment trains a multilayer perceptron, a clean CNN, and an identical CNN with random black rectangles. Each receives ten epochs. The comparison uses a single matched pair of CNN initializations. All indices and rectangle coordinates are zero-based.

## Run from the folder containing Code and Results

Open a terminal in the extracted course submission's `Final Project Files` folder or in the repository's `project` folder. Both use sibling `Code` and `Results` directories. Use 64-bit Python 3.12. The recorded run used Python 3.12.14, PyTorch 2.14.0+cpu, NumPy 2.5.2, Pillow 12.3.0, four CPU threads, and deterministic PyTorch operations. Hardware and library differences can change floating-point results.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r Code/requirements.txt
.\.venv\Scripts\python Code/fetch_dataset.py --check-only
$env:OMP_WAIT_POLICY = "PASSIVE"
$env:KMP_BLOCKTIME = "1"
.\.venv\Scripts\python Code/train.py --threads 4
```

Place the four original gzip IDX files in `Data/Fashion-MNIST` alongside `Code` and `Results`. The original workspace also supports `../materials/Fashion-MNIST`. If the four files are missing, run `python Code/fetch_dataset.py` to download and verify them. Existing valid copies work offline. The training program checks the published MD5 values and IDX headers. On Linux or macOS, substitute `.venv/bin/python` for the Windows interpreter path. [Publisher's data directory](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion)

The script resumes from each model's latest completed epoch if a `*_resume.pt` file exists under `Results`. Otherwise it trains from the fixed initialization, then evaluates its best checkpoint. To start an independent replication while preserving the supplied results, set both output paths first.

```powershell
$env:FASHION_RESULTS = Join-Path (Get-Location) "replication/Results"
$env:FASHION_STATUS = Join-Path (Get-Location) "replication/training.json"
.\.venv\Scripts\python Code/train.py --threads 4
```

The optional `FASHION_DATA` environment variable points to a different directory containing the four gzip files. To repeat only the evaluation or audit, run `Code/evaluate.py` or `Code/verify_results.py` with the same Python executable, data and results paths. Clear the override variables to return to the original project paths.

For an independent full replay, run `python Code/replay_predictions.py`. It uses the best weights, the archived rectangle coordinates, and the official test images to recompute each of the 150,000 saved predictions. The default data and results paths are siblings of `Code`, and `--data` and `--results` can override them.

To redraw all four measured figures from saved results, run `python Code/plot_results.py`. This needs only NumPy, Matplotlib and the supplied CSV, JSON and example images. Figures are saved in `Results/figures`. Use `--results` to select another run.

## Training and evaluation

- Each class contributes 5,000 training, 1,000 validation, and 1,000 official test images. Pixel intensities are divided by 255.
- The MLP has a 128-unit ReLU hidden layer. The two CNNs each use 3 × 3 convolutions with 16 and 32 channels, ReLU and 2 × 2 max pooling after each convolution, then a 128-unit ReLU hidden layer. The MLP has 101,770 trainable parameters. Each CNN has 206,922.
- All models use Adam, cross-entropy, a learning rate of 0.001 and batches of 64. The CNNs receive identical initial weights and minibatch orders. The augmentation draws use a separate generator. Retain the epoch with the highest clean validation accuracy, taking the earliest epoch on a tie.
- The masked CNN independently covers each training image with probability 0.5 on every pass. When a mask is applied, it draws one of four rectangles uniformly, optionally transposes it with equal probability, and selects an integer location uniformly inside the frame. The fill value is zero. Clean training and validation images use their original pixels.
- The four sizes are 7 × 11, 10 × 16, 13 × 18 and 15 × 21 pixels, up to transpose. These cover 9.82%, 20.41%, 29.85% and 40.18% of the 784 image pixels. The fifth condition is the original image. Masks may cover background. Each set of test inputs is generated once and reused for all models. Training does not use the official test split.
- Epoch training loss is a sample-weighted mean of minibatch losses observed during optimization. Validation loss and accuracy are computed on the clean validation set with weights fixed at epoch end. Test accuracy uses the chosen checkpoint and all 10,000 official test images at each coverage level.

## Reading the outputs

| Results file | Contents |
| --- | --- |
| `config.json`, `split_indices.npz` | Seeds, software versions, architectures, parameter counts, hashes of initial weights, and original training indices for both splits |
| `history.csv`, `checkpoints.json` | Thirty epoch measurements and the selected epoch for each model |
| `*_best.pt`, `*_resume.pt` | Chosen weights for evaluation and latest optimizer/training state for resuming |
| `accuracy.csv`, `comparisons.csv` | Integer correct counts, fractional accuracies and model differences or drops in percentage points |
| `predictions.csv.gz`, `masks.csv.gz` | A prediction row per model, coverage and test index, plus a shared rectangle per coverage and test index |
| `confusion.csv` | Full counts for each true/predicted label pair for all 15 conditions |
| `example.json`, `example_original.png`, `example_covered.png` | A measured test pair, class names, predictions for each model, and the explicit outcome-based selection rule |
| `paired_counts_40.json` | Four mutually exclusive joint correctness counts for the CNNs at nominal 40% coverage |
| `training_samples.npz` | One original 28 × 28 uint8 training image per class with class ID and official training index |
| `verification.json` | Independent recount, checkpoint replay, sample checks and SHA-256 fingerprints of the main results |

The site reads atomic updates from `site/training.json`. Accuracy fields use fractions from 0 to 1. Coverage fields use the nominal percent from 0 to 40. To recover a saved rectangle from `masks.csv.gz`, set `image[top:top+height, left:left+width] = 0` in the original test image.
