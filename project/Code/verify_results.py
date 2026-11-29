"""Audit saved predictions, masks, split, chosen epochs and checkpoint replay."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import torch
from PIL import Image

from train import (CLASSES, COVERAGES, DIMS, KEYS, MODELS, RESULTS,
                   build_model, format_input, read_set, write_json)


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path,"rt",newline="",encoding="utf-8") as f:
        yield from csv.DictReader(f)


def verify():
    train_images,train_labels = read_set("train")
    test_images,test_labels = read_set("t10k")
    with np.load(RESULTS / "split_indices.npz") as z:
        train,valid = z["train"],z["validation"]
        assert np.array_equal(np.sort(np.r_[train,valid]),np.arange(60000))
        assert np.array_equal(np.bincount(train_labels[train]),np.full(10,5000))
        assert np.array_equal(np.bincount(train_labels[valid]),np.full(10,1000))
    assert np.all(np.bincount(test_labels) == 1000)
    configs = json.loads((RESULTS / "config.json").read_text(encoding="utf-8"))
    best = json.loads((RESULTS / "checkpoints.json").read_text(encoding="utf-8"))
    init = configs["initial_weight_sha256"]
    assert init["Clean CNN"] == init["Masked CNN"]
    assert configs["trainable_parameters"] == dict(zip(MODELS,(101770,206922,206922)))
    history = list(read_csv(RESULTS / "history.csv"))
    for name in MODELS:
        records = [r for r in history if r["model"] == name]
        assert [int(r["epoch"]) for r in records] == list(range(1,11))
        top = max(records,key=lambda r:float(r["val_accuracy"]))
        assert int(top["epoch"]) == best[name]["epoch"]
        assert float(top["val_accuracy"]) == best[name]["val_accuracy"]
    masks = np.full((5,10000,4),-1,dtype=np.int16)
    for row in read_csv(RESULTS / "masks.csv.gz"):
        index,coverage,top,left,height,width = [int(row[k]) for k in ("test_index","coverage","top","left","height","width")]
        j = COVERAGES.index(coverage)
        assert 0 <= index < 10000 and masks[j,index,0] == -1
        assert 0 <= top <= 28-height and 0 <= left <= 28-width
        assert sorted((height,width)) == sorted(DIMS[j])
        assert float(row["actual_fraction"]) == height*width/784
        masks[j,index] = top,left,height,width
    assert np.all(masks >= 0)
    predictions = np.full((3,5,10000),-1,dtype=np.int8)
    counts = Counter()
    for row in read_csv(RESULTS / "predictions.csv.gz"):
        idx,coverage,true,pred = [int(row[k]) for k in ("test_index","coverage","true","pred")]
        i,j = MODELS.index(row["model"]),COVERAGES.index(coverage)
        assert 0 <= idx < 10000 and 0 <= pred < 10
        assert true == test_labels[idx] and predictions[i,j,idx] == -1
        predictions[i,j,idx] = pred
        counts[i,j,true,pred] += 1
    assert np.all(predictions >= 0)
    cmrows = list(read_csv(RESULTS / "confusion.csv"))
    assert len(cmrows) == 1500
    unique = set()
    for row in cmrows:
        key = MODELS.index(row["model"]),COVERAGES.index(int(row["coverage"])),int(row["true"]),int(row["pred"])
        assert key not in unique and int(row["count"]) == counts[key]
        unique.add(key)
    metricrows = list(read_csv(RESULTS / "accuracy.csv"))
    assert len(metricrows) == 15
    observed = set()
    for r in metricrows:
        i,j = MODELS.index(r["model"]),COVERAGES.index(int(r["coverage"]))
        assert (i,j) not in observed
        observed.add((i,j))
        correct = sum(counts[i,j,k,k] for k in range(10))
        assert correct == int(r["correct"]) and int(r["total"]) == 10000 and correct/10000 == float(r["accuracy"])
    for r in read_csv(RESULTS / "comparisons.csv"):
        j = COVERAGES.index(int(r["coverage"]))
        n = [[np.count_nonzero(predictions[i,k] == test_labels) for k in (0,j)] for i in range(3)]
        assert float(r["masked_minus_clean_cnn_pp"]) == (n[2][1] - n[1][1])/100
        for i,column in enumerate(("mlp_drop_from_clean_pp","clean_cnn_drop_from_clean_pp","masked_cnn_drop_from_clean_pp")):
            assert float(r[column]) == (n[i][0] - n[i][1])/100
    paired = json.loads((RESULTS / "paired_counts_40.json").read_text(encoding="utf-8"))
    clean_success = predictions[1,4] == test_labels
    masked_success = predictions[2,4] == test_labels
    joint_counts = Counter(zip(clean_success,masked_success))
    assert paired == dict(both_correct=joint_counts[True,True],only_clean_cnn_correct=joint_counts[True,False],
                          only_masked_cnn_correct=joint_counts[False,True],both_incorrect=joint_counts[False,False])
    # Replay 256 fixed, evenly spaced test indices with independent NumPy rectangle slicing.
    sample = np.linspace(0,9999,256,dtype=int)
    with torch.inference_mode():
        for i,(name,key) in enumerate(zip(MODELS,KEYS)):
            model = build_model(name)
            if name != "MLP":
                model = model.to(memory_format=torch.channels_last)
            model.load_state_dict(torch.load(RESULTS/f"{key}_best.pt",map_location="cpu",weights_only=True))
            model.eval()
            for j in range(5):
                sub = test_images[sample].copy()
                for at,(top,left,h,w) in enumerate(masks[j,sample]):
                    sub[at,:,top:top+h,left:left+w] = 0
                guesses = model(format_input(torch.from_numpy(sub).float().div_(255),name)).argmax(1).numpy()
                assert np.array_equal(guesses,predictions[i,j,sample])
    example = json.loads((RESULTS / "example.json").read_text(encoding="utf-8"))
    candidates = np.flatnonzero((predictions[1,0] == test_labels) & (predictions[2,0] == test_labels) &
                                (predictions[1,4] != test_labels) & (predictions[2,4] == test_labels))
    index = int(candidates[0]) if len(candidates) else 0
    assert index == example["test_index"] and len(candidates) == example["matching_cases"]
    assert example["true"] == test_labels[index] and example["true_class"] == CLASSES[test_labels[index]]
    region = np.array([example[k] for k in ("top","left","height","width")])
    assert np.array_equal(region,masks[4,index])
    original = test_images[index,0]
    expected = original.copy()
    t,l,h,w = region
    expected[t:t+h,l:l+w]=0
    for fname,arr in [(example["original_file"],original),(example["covered_file"],expected)]:
        with Image.open(RESULTS / fname) as im:
            assert np.array_equal(np.asarray(im),np.repeat(np.repeat(arr,10,axis=0),10,axis=1))
    for i,name in enumerate(MODELS):
        assert example["predictions"][name] == dict(clean=int(predictions[i,0,index]),covered=int(predictions[i,4,index]))
    with np.load(RESULTS / "training_samples.npz") as z:
        ids = z["train_index"]
        assert set(ids) <= set(train) and np.array_equal(np.sort(z["labels"]),np.arange(10))
        assert np.array_equal(z["images"],train_images[ids,0]) and np.array_equal(z["labels"],train_labels[ids])
    filenames = ["predictions.csv.gz","masks.csv.gz","accuracy.csv","history.csv","confusion.csv","comparisons.csv",
                 "split_indices.npz","config.json","checkpoints.json","example.json","paired_counts_40.json",
                 "example_original.png","example_covered.png","training_samples.npz"] + [k+"_best.pt" for k in KEYS]
    report = dict(status="passed",verified_at_utc=datetime.now(timezone.utc).isoformat(),
                  training_indices=50000,validation_indices=10000,test_indices=10000,
                  rectangle_records_including_clean=50000,unique_prediction_records=150000,
                  metrics_recounted=15,confusion_cells_recounted=1500,checkpoint_predictions_replayed=3*5*256,
                  history_epochs=30,selected_checkpoints_verified=3,matched_cnn_initialization=True,
                  paired_example_correct=True,training_samples_verified=10,
                  sha256={n:hashlib.sha256((RESULTS/n).read_bytes()).hexdigest() for n in filenames})
    write_json(RESULTS / "verification.json",report)
    print("Verified 150,000 predictions, 50,000 rectangles, 15 accuracies, and 3,840 checkpoint predictions.",flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verify()
