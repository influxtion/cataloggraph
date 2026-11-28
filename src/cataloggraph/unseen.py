"""Independent WDC Products 80%-corner-case, 100%-unseen verification protocol."""

import gzip
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .data import fetch, write_json

URL = "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-products/"
MAIN = "b2044939cee5ea6f12148a2f3551508de3cb77660dfc91767c44daaf9d8a9c4a"
ADD = "15bb323e9aff4771be1baaeb048c9b6ef7459446ccbadca61cc9cb1272cb4143"
PARTS = {
    "train": "wdcproducts80cc20rnd000un_train_large.json.gz",
    "valid": "wdcproducts80cc20rnd100un_valid_large.json.gz",
    "test": "wdcproducts80cc20rnd100un_gs.json.gz",
}


def read(split):
    name = "val_pair.zip" if split == "valid" else "80pair.zip"
    path = Path("data/raw") / name
    fetch(path, URL + name, ADD if split == "valid" else MAIN)
    with zipfile.ZipFile(path) as outer:
        raw = outer
        if split == "valid":
            raw = zipfile.ZipFile(io.BytesIO(outer.read("80pair_addvalid.zip")))
        with raw.open(PARTS[split]) as member, gzip.GzipFile(fileobj=member) as lines:
            records, labels = [], []
            for line in lines:
                row = json.loads(line)
                pair = []
                for side in ("left", "right"):
                    r = {
                        k: (row.get(k + "_" + side) or "")
                        for k in ("id", "title", "brand", "description")
                    }
                    r.update(source="", entity_id=str(row["cluster_id_" + side]))
                    pair.append(r)
                records.append(tuple(pair))
                labels.append(int(row["label"]))
    return records, np.asarray(labels, dtype=np.int64)


def training():
    train, labels = read("train")
    valid, targets = read("valid")
    train_entities = entities(train)
    mask = np.array(
        [all(r["entity_id"] not in train_entities for r in pair) for pair in valid]
    )
    write_json(
        "reports/unseen-development.json",
        dict(
            archives={"80pair.zip": MAIN, "val_pair.zip": ADD},
            files=PARTS,
            training_pairs=len(train),
            training_positive=int(labels.sum()),
            validation_pairs=len(valid),
            validation_positive=int(targets.sum()),
            train_entities=len(train_entities),
            validation_entities=len(entities(valid)),
            train_validation_entity_overlap=len(train_entities & entities(valid)),
            selection_pairs=int(mask.sum()),
            selection_positives=int(targets[mask].sum()),
            selection="both validation entities absent from training",
        ),
    )
    return train, [p for p, keep in zip(valid, mask) if keep], labels, targets[mask]


def entities(pairs):
    return {r["entity_id"] for pair in pairs for r in pair}


if __name__ == "__main__":
    from .train import run

    run(seed=17, folder="models/unseen", epochs=5, max_length=192, dataset=training())
