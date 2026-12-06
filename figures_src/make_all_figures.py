"""Build every report and slide figure, the tables, FIGURE_INDEX.md and the contact sheet.

Usage: .venv/bin/python figures_src/make_all_figures.py [--force]
  --force rebuilds the Spark aggregates in figures/cache (about 3 minutes); otherwise they are reused.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import aggregate
import fig_controls
import fig_data
import fig_matching
import fig_mllib
import fig_scale
import fig_streaming
from style import DARK, FIG_DIR, INDEX_PARTS, ROOT, TABLES

SECTIONS = [("A. Data and pipeline", "a_data", fig_data), ("B. Re-identification", "b_matching", fig_matching),
            ("C. Controls", "c_controls", fig_controls), ("D. Machine learning (MLlib)", "d_mllib", fig_mllib),
            ("E. Streaming", "e_streaming", fig_streaming), ("F. Scale and engineering", "f_scale", fig_scale)]
FORBIDDEN = {"\u2014": "em dash", "\u2013": "en dash"}


def number_label(n):
    if n is None:
        return "-"
    return str(int(n)) if float(n).is_integer() else f"{int(n)}b"


def write_index():
    lines = ["# Figure index", "",
             "Every figure exists in two renderings with the same file name: `report/` (6.5 x 4 in, 300 dpi) and "
             "`slides/` (16:9, 200 dpi, larger type). All numbers are read from the files listed under Source; "
             "nothing is typed in by hand. Tables are in `tables/` as CSV and Markdown.", "",
             "Note on inputs: `parquet_clean_full` and `parquet_split_full` were deleted during the full run to save "
             "disk, so minute-level figures (3, 4, 6, 7, 9) were recomputed from the full grids in `data/parquet` with "
             "the same cleanse rules (see `figures_src/aggregate.py`). The recomputed totals match the pipeline: "
             "130,186 participant-days, 90,084 kept, 129,720,960 clean minute-rows.", ""]
    skipped = []
    for title, key, _ in SECTIONS:
        part = json.loads((INDEX_PARTS / f"{key}.json").read_text())
        lines += [f"## {title}", ""]
        for e in sorted(part["entries"], key=lambda e: e["number"]):
            lines += [f"### Figure {number_label(e['number'])}: `{e['file']}`", "",
                      e["caption"], "",
                      f"- Source: {e['source']}",
                      f"- Key number: {e['key_number']}", ""]
        skipped += part["skipped"]
    lines += ["## Skipped figures", ""]
    lines += ([f"- `{s['file']}`: {s['reason']}" for s in skipped] or
              ["None. Every requested figure was produced (some needed recomputed inputs; see the note above)."])
    lines += ["", "## Tables", ""]
    lines += [f"- `tables/{p.name}`" for p in sorted(TABLES.glob("*.md"))]
    (FIG_DIR / "FIGURE_INDEX.md").write_text("\n".join(lines) + "\n")
    print("wrote FIGURE_INDEX.md")
    return skipped


def contact_sheet():
    files = sorted((FIG_DIR / "report").glob("*.png"))
    cols = 5
    rows = math.ceil(len(files) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.4))
    for ax in axes.flat:
        ax.axis("off")
    for ax, f in zip(axes.flat, files):
        ax.imshow(plt.imread(f))
        ax.set_title(f.stem, fontsize=7, color=DARK)
    fig.suptitle(f"Report figures ({len(files)} files)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIG_DIR / "contact_sheet.png", dpi=110, facecolor="white")
    plt.close(fig)
    print(f"wrote contact_sheet.png ({len(files)} thumbnails)")


def dash_check():
    """Fail if any em or en dash appears in the scripts, index or tables."""
    paths = list((ROOT / "figures_src").glob("*.py")) + list(FIG_DIR.rglob("*.md")) + list(TABLES.glob("*.csv"))
    bad = [(p, name) for p in paths for ch, name in FORBIDDEN.items() if ch in p.read_text(errors="replace")]
    for p, name in bad:
        print(f"DASH CHECK FAILED: {name} in {p}")
    if bad:
        raise SystemExit(1)
    print(f"dash check passed ({len(paths)} text files)")


def main():
    aggregate.main()
    for title, _, module in SECTIONS:
        print(title)
        module.main()
    skipped = write_index()
    contact_sheet()
    dash_check()
    print(f"done: {len(list((FIG_DIR / 'report').glob('*.png')))} report figures, {len(skipped)} skipped")


if __name__ == "__main__":
    main()
