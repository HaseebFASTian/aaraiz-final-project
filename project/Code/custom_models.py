"""Register additional Fashion-MNIST classifiers by their command-line names."""
from torch import nn

from train import KEYS as COURSE_KEYS


def make_linear():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 10),
    )


CUSTOM_MODELS = {
    "linear": make_linear,
}

for key in CUSTOM_MODELS:
    if not key.isidentifier() or key in COURSE_KEYS:
        raise ValueError(f"Choose a unique Python identifier for the extra model, instead of {key!r}.")
