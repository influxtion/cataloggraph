"""Pinned public datasets. Ground truth is stored as metadata and never serialized into model text."""

import csv
import gzip
import hashlib
import io
import json
import os
import tarfile
import time
from tempfile import NamedTemporaryFile
from contextlib import contextmanager
from urllib.error import HTTPError, URLError
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

WDC_URL = "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/data/wdc-block/wdcproducts80cc20rnd050un_block_m_train_l.zip"
WDC_HASH = "09dcd8e331f7a916c417bd244fbc40f3e058067ddd4423694649cfcc289f047f"
ALASKA_URL = "https://raw.githubusercontent.com/merialdo/research.alaska/fb452aef32cd648eae4bcbdc984789b7f6f07960/monitor.tar.gz"
ALASKA_HASH = "9084b8998d5afa283865dfcf8e1f3cc4137f6befbe431903a4d83df4b3f7b45d"
WDC = Path("data/raw/wdc-block.zip")
ALASKA = Path("data/raw/alaska-monitor.tar.gz")
csv.field_size_limit(32 * 1024 * 1024)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def staging_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as tmp:
        name = Path(tmp.name)
    try:
        yield name
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def fetch(path, url, digest):
    if path.exists() and sha256(path) == digest:
        return
    with staging_file(path) as partial:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=120) as response, partial.open("wb") as dest:
                    while chunk := response.read(1024 * 1024):
                        dest.write(chunk)
                break
            except (HTTPError, URLError, TimeoutError) as exc:
                retryable = not isinstance(exc, HTTPError) or exc.code in (
                    429,
                    500,
                    502,
                    503,
                    504,
                )
                if not retryable or attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
        if sha256(partial) != digest:
            raise ValueError(f"Unexpected archive content from {url}")


def write_json(path, obj):
    with staging_file(path) as tmp:
        tmp.write_text(
            json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf8",
        )


def read_rows(name):
    if sha256(WDC) != WDC_HASH:
        raise ValueError(
            "WDC archive checksum mismatch. Restore the pinned archive with prepare."
        )
    with zipfile.ZipFile(WDC) as z:
        (member,) = [n for n in z.namelist() if n.endswith("/" + name + ".csv")]
        with z.open(member) as stream:
            yield from csv.DictReader(
                io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
            )


def table(side):
    records = {}
    for row in read_rows("table" + side):
        try:
            source = urlsplit(row["page_url"]).hostname or ""
        except ValueError:
            source = ""
        records[row["id"]] = dict(
            id=row["id"],
            brand=row["brand"],
            title=row["title"],
            description=row["description"],
            source=source,
            entity_id=row["cluster_id"],
        )
    return records


def pairs(split):
    if split not in {"train", "valid", "test"}:
        raise ValueError(split)
    return [(r["ltable_id"], r["rtable_id"], int(r["label"])) for r in read_rows(split)]


def join(rows, left, right):
    return [(left[a], right[b]) for a, b, _ in rows]


def field(value):
    if isinstance(value, list):
        return " ".join(map(str, value))
    return str(value or "")


def prepare():
    fetch(WDC, WDC_URL, WDC_HASH)
    fetch(ALASKA, ALASKA_URL, ALASKA_HASH)
    out = Path("data/alaska")
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(
        fileobj=io.BytesIO(gzip.decompress(ALASKA.read_bytes())), mode="r:"
    ) as arch:
        members = {
            "/".join(m.name.split("/")[-2:]): m
            for m in arch
            if m.name.endswith(".json")
        }
        labels = arch.extractfile(
            "monitor/monitor_ground_truths/monitor_entity_resolution_gt.csv"
        )
        owners = defaultdict(set)
        rows = 0
        for label in csv.DictReader(io.TextIOWrapper(labels, encoding="utf-8-sig")):
            owners[label["spec_id"]].add(label["entity_id"])
            rows += 1
        records, ambiguous, missing = [], [], []
        for listing, groups in sorted(owners.items()):
            if len(groups) != 1:
                ambiguous.append(listing)
                continue
            member = members.get(listing.replace("//", "/") + ".json")
            if member is None:
                missing.append(listing)
                continue
            product = json.load(arch.extractfile(member))
            # Keep marketplace attributes only. Archive paths and identity annotations are metadata.
            brand = next(
                (
                    field(v)
                    for k, v in product.items()
                    if k.casefold() in {"brand", "manufacturer"}
                ),
                "",
            )
            attrs = " ".join(
                f"{k} {field(v)}" for k, v in product.items() if k != "<page title>"
            )
            records.append(
                dict(
                    id=listing,
                    title=field(product.get("<page title>")),
                    description=attrs[:3000],
                    brand=brand,
                    source=listing.split("//")[0],
                    entity_id=next(iter(groups)),
                )
            )
    entities = sorted(
        {r["entity_id"] for r in records},
        key=lambda e: hashlib.sha256(("alaska-audit-v1/" + e).encode()).digest(),
    )
    calib = set(entities[: len(entities) // 4])
    manifests = {}
    for split, is_cal in [("calibration", True), ("test", False)]:
        selected = [r for r in records if (r["entity_id"] in calib) == is_cal]
        path = out / (split + ".jsonl")
        with (
            staging_file(path) as tmp,
            tmp.open("w", encoding="utf8", newline="\n") as f,
        ):
            for record in selected:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        manifests[split] = dict(
            records=len(selected),
            entities=len({r["entity_id"] for r in selected}),
            sha256=sha256(path),
        )
    write_json(
        "reports/data.json",
        dict(
            wdc=dict(url=WDC_URL, sha256=WDC_HASH),
            alaska=dict(
                url=ALASKA_URL,
                sha256=ALASKA_HASH,
                raw_assignments=rows,
                duplicate_assignments=rows - sum(map(len, owners.values())),
                ambiguous_excluded=ambiguous,
                missing_excluded=missing,
                partitions=manifests,
                partition_rule="first floor(n/4) sorted by sha256(alaska-audit-v1/<entity>) for calibration",
            ),
        ),
    )
