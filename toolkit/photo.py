import argparse
from contextlib import contextmanager
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import cross_entropy

from fetch_dataset import read_set
from run_project import CLASSES, KEYS, RESULTS, build_model, split_indices


def pick_image():
    try:
        from tkinter import TclError, Tk, filedialog
    except ImportError:
        raise SystemExit("No file picker available. Use --image PATH or --index N.")

    try:
        window = Tk()
        window.withdraw()
        try:
            chosen = filedialog.askopenfilename(
                parent=window,
                title="Choose one clothing photo",
                filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All files", "*.*")],
            )
        finally:
            window.destroy()
    except TclError:
        raise SystemExit("The file picker needs a desktop. Use --image PATH or --index N.")

    if not chosen:
        raise SystemExit("No photo selected.")
    return Path(chosen)


def read_photo(path, light_background):
    with Image.open(path) as original:
        photo = ImageOps.exif_transpose(original).convert("RGBA")

    background = "white" if light_background else "black"
    canvas = Image.new("RGBA", photo.size, background)
    canvas.alpha_composite(photo)
    gray = canvas.convert("L")
    if light_background:
        gray = ImageOps.invert(gray)

    square = ImageOps.pad(gray, (28, 28), method=Image.Resampling.BOX, color=0)
    pixels = np.asarray(square, dtype=np.float32) / 255
    return torch.from_numpy(pixels).reshape(1, 1, 28, 28)


def read_dataset_image(index, action):
    if action == "learn":
        images, labels = read_set("train")
        split = "training"
    else:
        images, labels = read_set("t10k")
        split = "test"

    if not 0 <= index < len(labels):
        raise ValueError(f"Use an index from 0 to {len(labels) - 1} for {action}.")
    if action == "learn":
        training_rows, _ = split_indices(labels)
        if index not in training_rows:
            raise ValueError(f"Index {index} belongs to validation. Use a training row such as --index 18.")

    pixels = torch.tensor(images[index], dtype=torch.float32) / 255
    image = pixels.unsqueeze(0)
    return image, int(labels[index]), f"Fashion-MNIST {split} index {index}"


def get_input(args):
    if args.index is not None:
        return read_dataset_image(args.index, args.action)

    path = args.image or pick_image()
    image = read_photo(path, args.light_background)
    label = CLASSES.index(args.label) if args.label else None
    return image, label, path.name


def load_classifier(model_name, weights):
    if not weights.is_file():
        raise ValueError(f"Checkpoint missing: {weights}. Use --weights to select a trained model.")

    model = build_model(model_name)
    try:
        saved_weights = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(saved_weights)
    except (OSError, RuntimeError, TypeError, UnpicklingError, EOFError) as error:
        raise ValueError(
            f"Cannot load {weights.name} for {model_name}. Check --model and --weights. {error}"
        ) from error
    model.eval()
    return model


@torch.inference_mode()
def predict(model, image):
    output = model(image)
    scores = output.softmax(dim=1)[0]
    best = int(scores.argmax())
    print(f"Predicted class: {CLASSES[best]}  |  Model score: {scores[best]:.2%}")
    return scores


def learn(model, image, label):
    model.requires_grad_(False)
    last_layer = model[-1]
    last_layer.requires_grad_(True)
    optimizer = torch.optim.SGD(last_layer.parameters(), lr=0.001)
    target = torch.tensor([label])

    for _ in range(5):
        optimizer.zero_grad()
        output = model(image)
        loss = cross_entropy(output, target)
        loss.backward()
        optimizer.step()


@contextmanager
def new_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("xb")
    try:
        with stream:
            yield stream
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def draw_preview(preview, image, source, label):
    preview.imshow(image[0, 0], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    preview.set_axis_off()
    if len(source) > 32:
        source = source[:16] + "..." + source[-12:]
    preview.set_title(source, fontsize=11, pad=10, parse_math=False)
    if label is not None:
        preview.text(0.5, -0.08, f"True label: {CLASSES[label]}", ha="center", transform=preview.transAxes)


def draw_scores(chart, scores, model_name):
    from matplotlib.ticker import PercentFormatter

    best = int(scores.argmax())
    colors = ["#7291b4"] * len(CLASSES)
    colors[best] = "#00786b"
    bars = chart.barh(CLASSES, scores.numpy(), color=colors, height=0.64)
    percentages = [f"{score:.2%}" for score in scores]
    chart.bar_label(bars, labels=percentages, padding=5)
    chart.invert_yaxis()
    chart.set_xlim(0, 1.2)
    chart.set_xticks(np.linspace(0, 1, 6))
    chart.xaxis.set_major_formatter(PercentFormatter(1))
    chart.set_axisbelow(True)
    chart.grid(axis="x", color="#e3e8ec")
    chart.spines[:].set_visible(False)
    chart.tick_params(length=0)
    chart.set_xlabel("Class probability")
    chart.set_title(f"{model_name} predicts {CLASSES[best]}", loc="left", weight="bold")


def plot_scores(path, image, scores, model_name, label, source):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (preview, chart) = plt.subplots(
        1, 2, figsize=(10, 5), width_ratios=(1, 1.65), layout="constrained"
    )
    try:
        draw_preview(preview, image, source, label)
        draw_scores(chart, scores, model_name)
        with new_file(path) as output:
            figure.savefig(output, format=path.suffix[1:].lower(), dpi=160)
    finally:
        plt.close(figure)
    print(f"Saved plot: {path.resolve()}")


def make_parser():
    parser = argparse.ArgumentParser(description="Classify one clothing image or update a saved classifier.")
    parser.add_argument("action", nargs="?", choices=("predict", "learn"), default="predict")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="Local photo path. Omit both inputs to open the file picker.")
    source.add_argument("--index", type=int, help="Original Fashion-MNIST row, test for predict or training for learn")
    parser.add_argument("--model", choices=KEYS, help="Classifier name (default: masked_cnn)")
    parser.add_argument("--weights", type=Path, help="Matching custom checkpoint for the selected model")
    parser.add_argument("--label", choices=CLASSES, help="Correct class for learning from a personal photo")
    parser.add_argument("--save", type=Path, help="New .pt file for the updated model")
    parser.add_argument("--plot", type=Path, help="New PNG, JPG, PDF or SVG showing the image and class scores")
    parser.add_argument("--light-background", action="store_true", help="Invert a dark item on a light background")
    return parser


def choose_model(args):
    saved_models = {f"{name}_best.pt": name for name in KEYS}
    model_name = args.model
    if args.weights:
        saved_name = saved_models.get(args.weights.name.lower())
        if saved_name and model_name and saved_name != model_name:
            raise ValueError(f"{args.weights.name} belongs to --model {saved_name}.")
        if saved_name:
            model_name = saved_name

    if args.save and args.save.name.lower() in saved_models:
        raise ValueError("Use a distinct name for practice weights, such as shirt.pt.")

    model_name = model_name or "masked_cnn"
    weights = args.weights or RESULTS / f"{model_name}_best.pt"
    return model_name, weights


def check_options(args):
    if args.index is not None and (args.label or args.light_background):
        raise ValueError("Dataset rows already have labels and dark backgrounds. Omit --label and --light-background.")

    if args.action == "learn":
        if args.index is None and not args.label:
            raise ValueError("Learning from a personal photo requires its correct --label.")
        if not args.save or args.save.suffix.lower() != ".pt":
            raise ValueError("Use --save with a new .pt filename for learn.")
    elif args.label or args.save:
        raise ValueError("--label and --save apply to learn.")

    if args.plot and args.plot.suffix.lower() not in (".png", ".jpg", ".jpeg", ".pdf", ".svg"):
        raise ValueError("Choose a PNG, JPG, PDF or SVG filename for --plot.")
    for path in (args.save, args.plot):
        if path and path.exists():
            raise ValueError(f"{path} already exists. Choose a new filename.")


def run(args):
    model_name, weights = choose_model(args)
    check_options(args)
    torch.set_num_threads(2)
    model = load_classifier(model_name, weights)
    image, label, source = get_input(args)

    print(f"Input: {source}  |  Model: {model_name}  |  Weights: {weights.name}")
    if label is not None:
        print(f"True label: {CLASSES[label]}")
    scores = predict(model, image)

    if args.action == "learn":
        before = scores[label]
        learn(model, image, label)
        print("After five updates to the last layer")
        scores = predict(model, image)
        print(f"Score for {CLASSES[label]}: {before:.5%} -> {scores[label]:.5%}")
        with new_file(args.save) as output:
            torch.save(model.state_dict(), output)
        print(f"Saved practice weights: {args.save.resolve()}")

    if args.plot:
        plot_scores(args.plot, image, scores, model_name, label, source)


def main():
    parser = make_parser()
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
