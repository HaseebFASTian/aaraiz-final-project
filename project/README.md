# Clothing Recognition with Partially Covered Images

Aaraiz Masood · ECE 466 Deep Learning

The experiment compares an MLP, a clean CNN and a CNN trained with random rectangular masks. The official 10,000 Fashion-MNIST test images are shared across all three models under five coverage conditions.

| Nominal image coverage | MLP | Clean CNN | Masked CNN |
| ---: | ---: | ---: | ---: |
| 0% | 87.55% | 91.36% | 91.20% |
| 10% | 80.91% | 81.07% | 89.91% |
| 20% | 68.99% | 66.83% | 89.07% |
| 30% | 62.10% | 56.05% | 88.00% |
| 40% | 54.05% | 46.49% | 86.26% |

## Use the submission

- **Report/** contains the English report in editable Word and PDF formats.
- **Presentation/** contains the English PowerPoint with timed speaker notes and a slide PDF. The last two slides are Q&A backups. Open Presenter View or Notes to read the talk.
- **Code/** contains training, evaluation, plotting, and verification scripts. Follow [the reproduction instructions](Code/README.md). Run `python Code/replay_predictions.py` from this folder to repeat the independent full checkpoint replay.
- **Results/** contains the three validation-selected checkpoints, 30 epoch records, masks, all test predictions, confusion matrices, publication figures, and verification records. The full replay matched all 150,000 class predictions.
- **Data/Fashion-MNIST/** contains the original four IDX gzip files, publisher checksums, and license.

The offline submission also includes Dashboard/. From the submission folder, run `python -m http.server 8000` and open `http://localhost:8000/Dashboard/`. The GitHub repository keeps the deployed dashboard in site/.

[Public results and downloads](https://aaraiz-final-project.pages.dev/#results) · [Source repository](https://github.com/HaseebFASTian/aaraiz-final-project)
