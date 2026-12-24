# Occlusion Lab · ECE 466

Aaraiz Masood's Fashion-MNIST project studies how rectangular occlusion changes clothing recognition.

[Interactive results](https://aaraiz-final-project.pages.dev/#results) · [Experiment and reproduction guide](project/README.md) · [Download complete offline project](https://github.com/HaseebFASTian/aaraiz-final-project/releases/download/v1.0/ECE466-Final-Project.zip)

The dashboard is served from `site/` on the published GitHub revision. The `experiment-progress` branch records live training snapshots.

## Four-model reproduction

[Live demo](https://haseeb-deep-learning-lab.haseeb-tariq7669.workers.dev/#fashion) · [Staging](https://haseeb-deep-learning-lab-staging.haseeb-tariq7669.workers.dev/#fashion) · [All experiments](https://github.com/HaseebFASTian/deep-learning-lab)

The [Python toolkit](toolkit/README.md) adds a linear baseline, photo inference, fine-tuning and a replay check over 200,000 predictions. In this separate CPU run the masked CNN scored 86.26% with a 40% mask. The clean CNN scored 46.49% on the same inputs.

[Model code](toolkit/run_project.py) · [Checkpoints and measurements](toolkit/Results) · [Register a new model](project/Code/custom_models.py)
