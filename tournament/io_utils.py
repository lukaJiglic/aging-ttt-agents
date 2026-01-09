from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def ensure_dir(path: Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: Any, *, indent: int = 2) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=indent) + "\n", encoding="utf-8")


def open_csv_writer(path: Path, fieldnames: Sequence[str]) -> tuple[Any, csv.DictWriter]:
    path = Path(path)
    ensure_dir(path.parent)
    f = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=list(fieldnames))
    writer.writeheader()
    return f, writer


def write_csv_rows(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    f, writer = open_csv_writer(path, fieldnames)
    try:
        for row in rows:
            writer.writerow(dict(row))
    finally:
        f.close()

