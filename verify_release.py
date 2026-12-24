"""Reproduce the three-deletion experiment in Table 2 and check published artifacts."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ame.longitudinal_v4_unified import (
    LOCK_PATH,
    ROOT,
    eval_ambiguity_stream,
    guard,
    summarize_repair,
)
from paper.scripts.extract_paper_data import (
    OUT_DATA,
    OUT_TABLES,
    sha256_file,
    write_latex_tables,
)


def check_hash(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"Hash mismatch for {path.relative_to(ROOT)}")


def main() -> None:
    sys.addaudithook(guard)
    metrics = json.loads(OUT_DATA.read_bytes())
    check_hash(LOCK_PATH, metrics["hashes"]["lock"])
    for name, digest in json.loads(LOCK_PATH.read_bytes())["inputs"].items():
        if not name.startswith("results/"):
            check_hash(ROOT / name, digest)

    hashes = json.loads(OUT_DATA.with_name("figure_hashes.json").read_bytes())
    for name, digest in hashes.items():
        path = OUT_DATA if name == OUT_DATA.name else ROOT / "paper" / "figures" / name
        check_hash(path, digest)

    with TemporaryDirectory() as temp:
        write_latex_tables(metrics, Path(temp))
        for table in OUT_TABLES.glob("*.tex"):
            check_hash(table, sha256_file(Path(temp) / table.name))
        if {f.name for f in Path(temp).glob("*.tex")} != {
            f.name for f in OUT_TABLES.glob("*.tex")
        }:
            raise ValueError("Published table list differs from generated tables")

    result = summarize_repair([eval_ambiguity_stream(i) for i in range(120)])
    if result != metrics["summary"]["module_b"]["rediscovery"]:
        raise ValueError("Repair statistics differ from the archived results")
    print("Verified protocol sources, figure hashes and regenerated tables.")
    print(
        "Streams matching reconstruction after all three deletions:",
        result["all_three_joint"],
    )
    median = result["steps"][0]["indexed"]["positions_fraction"][0]
    print(f"Median fraction of positions reread on first deletion: {median:.2%}")


if __name__ == "__main__":
    main()
