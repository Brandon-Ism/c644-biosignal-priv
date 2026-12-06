"""Section F: scale and engineering (figures 32 to 34)."""
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import load
from style import (BLUE, DARK, GRAY, ROOT, Index, apply_style, pct, render, thousands, write_table)

idx = Index("f_scale")
LINE = re.compile(r"^(?:=+ (START|END)\s+(\S+) (\S+) =+|FAILED at (\S+) (\S+))$")


def stage_times():
    """Parse START/END/FAILED lines from every full-run log into one row per stage attempt."""
    logs = sorted((ROOT / "logs").glob("full_run_*.log"))
    if not logs:
        raise FileNotFoundError("no logs/full_run_*.log files")
    rows, open_ = [], {}
    for log in logs:
        for line in log.read_text(errors="replace").splitlines():
            m = LINE.match(line.strip())
            if not m:
                continue
            if m.group(1) == "START":
                open_[m.group(2)] = (pd.Timestamp(m.group(3)), log.name)
            elif m.group(1) == "END":
                start, name = open_.pop(m.group(2))
                rows.append((m.group(2), start, pd.Timestamp(m.group(3)), "completed", name))
            else:
                start, name = open_.pop(m.group(4))
                rows.append((m.group(4), start, pd.Timestamp(m.group(5)), "failed: disk full", name))
    t = pd.DataFrame(rows, columns=["stage", "start", "end", "status", "log"]).sort_values("start")
    t["minutes"] = (t["end"] - t["start"]).dt.total_seconds() / 60
    return t.reset_index(drop=True)


# 32. Stage runtimes ---------------------------------------------------------------------------------
def fig_runtimes():
    t = stage_times()
    stats = load.stats()["stages"]
    t["peak_rss_gib"] = [stats.get(s, {}).get("peak_process_tree_rss_gib") if st == "completed" else None
                         for s, st in zip(t["stage"], t["status"])]
    write_table(t.assign(start=t["start"].astype(str), end=t["end"].astype(str))[
                    ["stage", "status", "start", "end", "minutes", "peak_rss_gib", "log"]],
                "stage_runtimes", "Stage runtimes (full run, from the run logs)",
                {"minutes": lambda v: f"{v:.1f}", "peak_rss_gib": lambda v: f"{v:.1f}"})
    labels = [s if st == "completed" else f"{s} (attempt 1, {st})" for s, st in zip(t["stage"], t["status"])]

    def draw(fig, ax, mode):
        y = np.arange(len(t))[::-1]
        colors = [BLUE if st == "completed" else GRAY for st in t["status"]]
        bars = ax.barh(y, t["minutes"], color=colors, height=0.6)
        for b, m in zip(bars, t["minutes"]):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" {m:.1f}", va="center", fontsize="small")
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Wall-clock time (minutes)")
        ax.set_xlim(0, t["minutes"].max() * 1.15)
        ax.set_title("Runtime of each pipeline stage, full run")
        apply_style(ax, grid="x")

    render("32_stage_runtimes", draw)
    ok = t[t["status"] == "completed"]
    idx.add(32, "32_stage_runtimes",
            "Wall-clock time per stage from the START, END and FAILED lines of the two full-run logs. The gray bar "
            "is the first 13_mllib attempt, which ran out of disk in the LSH join; the stage was fixed and resumed.",
            "logs/full_run_20261128_073721.log, logs/full_run_resume13_20261128_082708.log",
            f"successful stages total {ok['minutes'].sum():.1f} min; longest {ok.loc[ok['minutes'].idxmax(), 'stage']} "
            f"({ok['minutes'].max():.1f} min)")


# 33. Rows at each stage ------------------------------------------------------------------------------
def fig_rows():
    s = load.stats()["stages"]
    days = s["04_cleanse"]["participant_days_ingested"]
    rows = [("Raw minute-rows\n(all grid days x 1,440)", days * 1440),
            ("Clean minute-rows\n(kept days)", s["04_cleanse"]["clean_minute_rows"]),
            ("Split minute-rows\n(6 days per person)", s["09_split"]["split_minute_rows"]),
            ("Raw participant-days", days),
            ("Feature rows\n(gallery + probe)", s["10_features"]["feature_rows"]),
            ("Matched probes", s["11_match"]["n_probes"])]

    def draw(fig, ax, mode):
        x = np.arange(len(rows))
        vals = [v for _, v in rows]
        bars = ax.bar(x, vals, color=[GRAY, BLUE, BLUE, GRAY, BLUE, BLUE], width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}", ha="center", va="bottom",
                    fontsize="x-small" if mode == "report" else "small")
        ax.set_yscale("log")
        ax.set_ylim(1e3, max(vals) * 12)
        ax.set_xticks(x)
        ax.set_xticklabels([n for n, _ in rows], fontsize="x-small" if mode == "report" else "small")
        ax.set_ylabel("Rows (log scale)")
        ax.set_title("Data volume at each stage, full run")
        apply_style(ax)

    render("33_rows_per_stage", draw)
    idx.add(33, "33_rows_per_stage",
            "Row counts recorded by the pipeline at each stage, on a log scale: minute-level tables (raw grids, "
            "clean, split), then participant-level tables (days, feature rows, matched probes).",
            "results_full/pipeline_stats.json",
            f"{days * 1440:,} raw minute-rows down to {s['11_match']['n_probes']:,} matched probes")


# 34. Sample vs full table -------------------------------------------------------------------------------
def fig_sample_full_table():
    s, f = load.sample_results(), load.full_results()
    spec = [("Participants (N)", "n", lambda v: f"{int(v):,}"),
            ("Chance rank-1 (1/N)", "chance", lambda v: pct(v, 4)),
            ("Rank-1 accuracy", "rank1", lambda v: pct(v, 2)),
            ("Rank-5 accuracy", "rank5", lambda v: pct(v, 2)),
            ("Rank-1 / chance", "times", lambda v: f"{v:,.0f}"),
            ("Within age-gender group rank-1", "within_rank1", lambda v: pct(v, 2)),
            ("Shuffled-minute rank-1", "shuffled_rank1", lambda v: pct(v, 3)),
            ("Gender AUC (random forest)", "gender_auc_rf", lambda v: f"{v:.3f}"),
            ("Gender AUC (logistic regression)", "gender_auc_lr", lambda v: f"{v:.3f}"),
            ("Streaming rank-1", "streaming_rank1", lambda v: pct(v, 2))]
    for r in (s, f):
        r["times"] = r["rank1"] / r["chance"]
    df = pd.DataFrame([(name, s[k], f[k]) for name, k, _ in spec], columns=["measure", "sample", "full"])
    shown = pd.DataFrame([(name, fmt(s[k]), fmt(f[k])) for name, k, fmt in spec],
                         columns=["Measure", f"Sample (N = {s['n']:,})", f"Full (N = {f['n']:,})"])
    df.to_csv(ROOT / "figures" / "tables" / "sample_vs_full.csv", index=False)
    (ROOT / "figures" / "tables" / "sample_vs_full.md").write_text(
        "# Sample and full-population runs\n\n" + __import__("style").markdown_table(shown))
    print("  table sample_vs_full")

    def draw(fig, ax, mode):
        ax.axis("off")
        table = ax.table(cellText=shown.values, colLabels=shown.columns, cellLoc="center", colLoc="center",
                         loc="center", colWidths=[0.5, 0.25, 0.25])
        table.auto_set_font_size(False)
        table.set_fontsize(8.5 if mode == "report" else 15)
        table.scale(1, 1.45 if mode == "report" else 1.7)
        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("#cccccc")
            cell.set_linewidth(0.6)
            if r == 0:
                cell.set_text_props(color="white")
                cell.set_facecolor(BLUE)
            if c == 0 and r > 0:
                cell.set_text_props(ha="left")
                cell._loc = "left"
        ax.set_title("Sample and full-population results")

    render("34_sample_vs_full_table", draw)
    idx.add(34, "34_sample_vs_full_table",
            "Headline numbers for the 3,000-participant sample run and the full-population run side by side. The "
            "same table is in tables/sample_vs_full.md.",
            "data/parquet_match_results, csv_controls, csv_mllib, stream_demo (sample); results_full (full)",
            f"rank-1 {pct(s['rank1'])} vs {pct(f['rank1'])}; times chance {s['times']:,.0f} vs {f['times']:,.0f}")


def main():
    for fn in [fig_runtimes, fig_rows, fig_sample_full_table]:
        try:
            fn()
        except FileNotFoundError as e:
            idx.skip(None, fn.__name__, f"missing input: {e}")
    idx.write()


if __name__ == "__main__":
    main()
