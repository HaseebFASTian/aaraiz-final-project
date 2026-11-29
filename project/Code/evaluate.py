"""Evaluate each validation-selected checkpoint on identical saved test rectangles."""
import csv
import gzip
import json

import numpy as np
import torch
from PIL import Image

from train import (CLASSES, COVERAGES, EPOCHS, KEYS, MODELS, RESULTS,
                   SEEDS, build_model, format_input, mask_pixels, publish,
                   read_set, rectangles, save_rows, write_json)


def write_masks(all_rects):
    path = RESULTS / "masks.csv.gz"
    with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("test_index","coverage","top","left","height","width","actual_fraction"))
        for coverage, rects in zip(COVERAGES, all_rects):
            for index,(top,left,height,width) in enumerate(rects):
                w.writerow((index,coverage,top,left,height,width,height*width/784))


def choose_example(raw, y, all_preds, all_rects):
    clean_at_0, masked_at_0 = all_preds[1,0], all_preds[2,0]
    clean_at_40, masked_at_40 = all_preds[1,-1], all_preds[2,-1]
    selected = np.flatnonzero((clean_at_0 == y) & (masked_at_0 == y) &
                              (clean_at_40 != y) & (masked_at_40 == y))
    idx = int(selected[0]) if len(selected) else 0
    t,l,h,w = map(int,all_rects[-1,idx])
    original = raw[idx,0].copy()
    covered = original.copy()
    covered[t:t+h,l:l+w] = 0
    for name,img in (("example_original",original), ("example_covered",covered)):
        Image.fromarray(img).resize((280,280),Image.Resampling.NEAREST).save(RESULTS / (name + ".png"))
    pairs = {name:{"clean":int(all_preds[j,0,idx]),"covered":int(all_preds[j,-1,idx])} for j,name in enumerate(MODELS)}
    info = dict(test_index=idx, true=int(y[idx]), true_class=CLASSES[int(y[idx])], coverage=40,
                top=t,left=l,height=h,width=w,actual_fraction=h*w/784,fill=0,
                class_names=CLASSES,predictions=pairs,matching_cases=int(len(selected)),
                selection="First official zero-based test index where both CNNs are correct clean, the clean CNN is wrong under 40% masking, and the masked CNN remains correct. Falls back to index 0 if none qualify.",
                original_file="example_original.png",covered_file="example_covered.png")
    write_json(RESULTS / "example.json",info)
    a,b = all_preds[1,-1] == y, all_preds[2,-1] == y
    write_json(RESULTS / "paired_counts_40.json", dict(both_correct=int((a&b).sum()),
               only_clean_cnn_correct=int((a&~b).sum()),only_masked_cnn_correct=int((~a&b).sum()),
               both_incorrect=int((~a&~b).sum())))


def export_training_samples():
    data, y = read_set("train")
    with np.load(RESULTS / "split_indices.npz") as saved:
        training = saved["train"]
    ids = np.array([min(training[y[training] == c]) for c in range(10)])
    np.savez_compressed(RESULTS / "training_samples.npz", images=data[ids,0], labels=y[ids], train_index=ids)


def evaluate_all(history):
    data,y = read_set("t10k")
    rng = np.random.default_rng(SEEDS["test_masks"])
    all_rects = np.stack([rectangles(np.full(len(y),level),rng) for level in range(len(COVERAGES))])
    write_masks(all_rects)
    # Each tensor is constructed once, then reused unchanged across the three models.
    original = torch.from_numpy(data.copy()).float().div_(255)
    inputs = [original] + [mask_pixels(original,rect) for rect in all_rects[1:]]
    all_preds = np.empty((len(MODELS),len(COVERAGES),len(y)),dtype=np.uint8)
    metrics, matrices = [], []
    for i,(name,key) in enumerate(zip(MODELS,KEYS)):
        model = build_model(name)
        if name != "MLP":
            model = model.to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(RESULTS / f"{key}_best.pt",map_location="cpu",weights_only=True))
        model.eval()
        with torch.inference_mode():
            for j,(coverage,images) in enumerate(zip(COVERAGES,inputs)):
                pred = all_preds[i,j]
                for start in range(0,len(y),256):
                    batch = format_input(images[start:start+256],name)
                    pred[start:start+len(batch)] = model(batch).argmax(1).numpy()
                correct = int((pred == y).sum())
                row = dict(model=name,coverage=coverage,accuracy=correct/len(y),correct=correct,total=len(y))
                metrics.append(row)
                cm = np.bincount(y.astype(np.int32)*10 + pred,minlength=100).reshape(10,10)
                assert int(np.trace(cm)) == correct and np.all(cm.sum(axis=1)==1000)
                for true in range(10):
                    for guess in range(10):
                        matrices.append(dict(model=name,coverage=coverage,true=true,pred=guess,count=int(cm[true,guess])))
                publish("evaluating",name,EPOCHS,history,f"Evaluated {len(metrics)} of 15 model and coverage conditions.",metrics)
                print(json.dumps(row),flush=True)
    save_rows(RESULTS / "accuracy.csv",metrics)
    save_rows(RESULTS / "confusion.csv",matrices)
    by = {(r["model"],r["coverage"]):r["correct"] for r in metrics}
    differences = []
    for level in COVERAGES:
        delta = (by["Masked CNN",level] - by["Clean CNN",level])/100
        differences.append(dict(coverage=level,masked_minus_clean_cnn_pp=delta,
              mlp_drop_from_clean_pp=(by["MLP",0]-by["MLP",level])/100,
              clean_cnn_drop_from_clean_pp=(by["Clean CNN",0]-by["Clean CNN",level])/100,
              masked_cnn_drop_from_clean_pp=(by["Masked CNN",0]-by["Masked CNN",level])/100))
    save_rows(RESULTS / "comparisons.csv",differences)
    with gzip.open(RESULTS / "predictions.csv.gz","wt",newline="",encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("model","coverage","test_index","true","pred"))
        for i,name in enumerate(MODELS):
            for j,level in enumerate(COVERAGES):
                w.writerows((name,level,k,int(truth),int(guess)) for k,(truth,guess) in enumerate(zip(y,all_preds[i,j])))
    choose_example(data,y,all_preds,all_rects)
    export_training_samples()
    from verify_results import verify
    verify()
    publish("complete","All models",EPOCHS,history,
            "30 epochs and all 15 test evaluations completed. Predictions, masks and counts verified.",metrics)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with (RESULTS / "history.csv").open(encoding="utf-8") as f:
        history = [dict(model=r["model"],epoch=int(r["epoch"]),train_loss=float(r["train_loss"]),
                        val_loss=float(r["val_loss"]),val_accuracy=float(r["val_accuracy"]),seconds=float(r["seconds"]))
                   for r in csv.DictReader(f)]
    evaluate_all(history)
