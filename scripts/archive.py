"""Keep every run in the repository: uv run python scripts/archive.py [restore]

runs/ is ignored by git and a cloud session's disk does not survive it, so results that are
not archived are lost. With no argument this packs each run under runs/ (a directory with a
config.json; smoke runs are left out) into archive/<split>__<name>.tar.gz and rewrites
archive/INDEX.md, a table of what each run is and which audits, reviews and replays it holds.
The archives are byte-for-byte reproducible, so a run that has not changed does not change
in git. `restore` unpacks every archive back into runs/.
"""

import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

RUNS, ARCHIVE = Path("runs"), Path("archive")
SKIP = {"smoke"}


def run_dirs() -> list[Path]:
    return sorted(
        p.parent for p in RUNS.glob("*/*/config.json") if p.parent.parent.name not in SKIP
    )


def pack(run: Path) -> Path:
    """A tar.gz of the run with fixed order, owners and times, so equal content packs equal."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for path in sorted(p for p in run.rglob("*") if p.is_file()):
            info = tarfile.TarInfo(str(path.relative_to(RUNS)))
            info.size = path.stat().st_size
            info.mode = 0o644
            with path.open("rb") as handle:
                tar.addfile(info, handle)
    out = ARCHIVE / f"{run.parent.name}__{run.name}.tar.gz"
    with out.open("wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as zipped:
        zipped.write(raw.getvalue())
    return out


def lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def describe(run: Path) -> str:
    cfg = json.loads((run / "config.json").read_text())
    episodes = lines(run / "episodes.jsonl")
    passed = sum(e["reward"] >= 1 for e in episodes) / len(episodes) if episodes else 0.0
    cost = sum(
        e["agent_cost_usd"]
        + e["user_cost_usd"]
        + e["sample_cost_usd"]
        + e.get("review_cost_usd", 0.0)
        + e.get("handoff_cost_usd", 0.0)
        for e in episodes
    )
    extras = sorted(
        p.name for p in run.glob("*.jsonl") if p.name not in ("episodes.jsonl", "decisions.jsonl")
    )
    condition = f"N={cfg['n_samples']}" + (", ask at the plan" if cfg.get("plan_ask") else "")
    return (
        f"| {run.parent.name}/{run.name} | {cfg['worker_models'][0]} | {cfg['domain']}/"
        f"{cfg['split']} | {condition} | {len(episodes)} | {passed:.3f} | ${cost:.2f} | "
        f"{', '.join(extras) or 'none'} |"
    )


def main() -> int:
    if sys.argv[1:] == ["restore"]:
        for archive in sorted(ARCHIVE.glob("*.tar.gz")):
            with tarfile.open(archive) as tar:
                tar.extractall(RUNS, filter="data")
            print(f"restored {archive.name}")
        return 0
    ARCHIVE.mkdir(exist_ok=True)
    rows = []
    for run in run_dirs():
        out = pack(run)
        rows.append(describe(run))
        print(f"{run} -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    header = (
        "# Archived runs\n\n"
        "Written by `scripts/archive.py`; restore with `uv run python scripts/archive.py restore`."
        "\nAudits, reviews and replays are the extra files listed for each run.\n\n"
        "| run | agent | tasks | condition | episodes | pass rate | cost | audits, reviews, "
        "replays |\n|---|---|---|---|---|---|---|---|\n"
    )
    (ARCHIVE / "INDEX.md").write_text(header + "\n".join(rows) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
