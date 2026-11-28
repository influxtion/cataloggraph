"""Package locally generated runtime artifacts without credentials or Python environments.

The archive is for local handoff, not a relicensing or public redistribution of
the upstream datasets/models. Source and the recorded explorer ship separately.
"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle(root, output):
    root = root.resolve()
    # Explicit allowlist avoids credentials, local databases, caches and venvs.
    selected = []
    for name in ("models", "data/raw", "data/alaska", "data/cache"):
        directory = root / name
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing artifact directory: {directory}")
        selected.extend(p for p in directory.rglob("*") if p.is_file())
    selected = sorted(p for p in selected if p.suffix not in {".log", ".tmp"})
    files = {
        p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": digest(p)}
        for p in selected
    }
    manifest = {
        "format": 1,
        "purpose": "Restore generated artifacts at the source repository root",
        "notice": "Upstream datasets and pretrained models retain their terms.",
        "files": files,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        for p in selected:
            archive.write(p, p.relative_to(root).as_posix())
        archive.writestr("ARTIFACTS.json", json.dumps(manifest, indent=2) + "\n")
    summary = {
        "archive": output.name,
        "bytes": output.stat().st_size,
        "sha256": digest(output),
        "files": len(files),
        "uncompressed_bytes": sum(v["bytes"] for v in files.values()),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps({**summary, **manifest}, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("artifacts/cataloggraph-runtime.zip"))
    args = parser.parse_args()
    bundle(args.root, args.output)
