"""Shared look for every report and slide figure.

render() draws each figure twice: once for the report column (6.5 x 4 in, 300 dpi)
and once for 16:9 slides (12 x 6.75 in, 200 dpi, larger fonts). Each draw function
receives the mode so it can adjust marker sizes or label density if needed.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path("/home/coder/biosig-priv")
DATA = ROOT / "data"
RESULTS = DATA / "results_full"
FIG_DIR = ROOT / "figures"
CACHE = FIG_DIR / "cache"
TABLES = FIG_DIR / "tables"
INDEX_PARTS = FIG_DIR / "index_parts"

BLUE = "#3b6ea5"
GRAY = "#9a9a9a"
ORANGE = "#d9822b"
DARK = "#222222"
LIGHT_BLUE = "#9db7d2"   # lighter tint of BLUE for a second related series
CMAP = "viridis"

MODES = {
    "report": {"size": (6.5, 4.0), "dpi": 300,
               "rc": {"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 10,
                      "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                      "figure.titlesize": 11}},
    "slides": {"size": (12.0, 6.75), "dpi": 200,
               "rc": {"font.size": 14, "axes.titlesize": 22, "axes.labelsize": 16,
                      "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
                      "figure.titlesize": 22}},
}
BASE_RC = {"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
           "text.color": DARK, "axes.labelcolor": DARK, "axes.edgecolor": DARK,
           "xtick.color": DARK, "ytick.color": DARK, "legend.frameon": False,
           "axes.titlelocation": "left", "axes.titleweight": "normal"}


def apply_style(ax, grid="y"):
    """Remove top/right spines; light gridlines on one axis only when they help."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, alpha=0.3, linewidth=0.6)
        ax.set_axisbelow(True)


def chance_line(ax, value, orientation="h", label="chance", **kw):
    style = dict(color=ORANGE, linestyle="--", linewidth=1.4, label=label)
    style.update(kw)
    return ax.axhline(value, **style) if orientation == "h" else ax.axvline(value, **style)


def pct(x, decimals=2):
    return f"{100 * x:.{decimals}f}%"


def thousands(n):
    return f"{int(round(n)):,}"


def percent_axis(ax, axis="y", decimals=1):
    fmt = mticker.FuncFormatter(lambda v, _: f"{100 * v:.{decimals}f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def thousands_axis(ax, axis="y"):
    fmt = mticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, name, mode):
    out = FIG_DIR / mode / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=MODES[mode]["dpi"], bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out


def render(name, draw, nrows=1, ncols=1, size=None, **subplot_kw):
    """Call draw(fig, axes, mode) for the report and slide versions and save both."""
    for mode, spec in MODES.items():
        with plt.rc_context({**BASE_RC, **spec["rc"]}):
            figsize = spec["size"] if size is None else size[mode]
            fig, axes = plt.subplots(nrows, ncols, figsize=figsize, **subplot_kw)
            draw(fig, axes, mode)
            fig.tight_layout()
            save(fig, name, mode)
    print(f"  made {name}")


# ---------- figure index and tables ----------

class Index:
    """Collects one entry per figure for FIGURE_INDEX.md (merged by make_all_figures.py)."""

    def __init__(self, section):
        self.section = section
        self.entries = []
        self.skipped = []

    def add(self, number, name, caption, source, key_number):
        self.entries.append({"number": number, "file": f"{name}.png", "caption": caption,
                             "source": source, "key_number": key_number})

    def skip(self, number, name, reason):
        print(f"  SKIPPED {name}: {reason}")
        self.skipped.append({"number": number, "file": f"{name}.png", "reason": reason})

    def write(self):
        INDEX_PARTS.mkdir(parents=True, exist_ok=True)
        (INDEX_PARTS / f"{self.section}.json").write_text(
            json.dumps({"entries": self.entries, "skipped": self.skipped}, indent=2) + "\n")


def markdown_table(df, float_format=None):
    float_format = float_format or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in float_format and v == v and v is not None:
                cells.append(float_format[c](v))
            elif isinstance(v, float):
                cells.append(f"{v:.4g}" if v == v else "")
            elif isinstance(v, int) and not isinstance(v, bool):
                cells.append(f"{v:,}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_table(df, name, title, float_format=None):
    """Save a table as CSV (raw values) and Markdown (formatted for reading)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)
    (TABLES / f"{name}.md").write_text(f"# {title}\n\n" + markdown_table(df, float_format))
    print(f"  table {name}")
