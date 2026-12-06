"""Section A: data and pipeline figures (1 to 9)."""
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

import load
from style import (BLUE, DARK, GRAY, LIGHT_BLUE, ORANGE, CMAP, Index, apply_style, pct,
                   percent_axis, render, thousands, thousands_axis, write_table)

idx = Index("a_data")


# 1. Pipeline diagram ---------------------------------------------------------
def fig_pipeline():
    rows = [
        [("Raw CSVs", "3 minute grids,\nsubject info"), ("Ingest", "PySpark,\nParquet"),
         ("Cleanse", "reshape, mask,\n600-minute rule"), ("Curate", "partition\nby cycle"),
         ("Enrich", "broadcast join\n(age, gender)"), ("Split", "window functions\n3 + 3 days")],
        [("Features", "113 per half\n(pivot, windows)"), ("Matching", "exact 1-NN,\ncross join"),
         ("Controls", "strata, shuffle,\nalt. splits"), ("MLlib", "LSH, logistic reg.,\nrandom forest"),
         ("Streaming", "Structured\nStreaming"), ("Results", "CSV and JSON\nsummaries")],
    ]

    def draw(fig, ax, mode):
        big = mode == "slides"
        name_size, tool_size = (15, 11.5) if big else (8, 6.2)
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 2.25)
        ax.axis("off")
        w, h = 0.78, 0.62
        centers = {}
        for r, row in enumerate(rows):
            y = 1.55 - r * 1.05
            for c, (name, tools) in enumerate(row):
                x = c + 0.5
                centers[(r, c)] = (x, y)
                edge = ORANGE if name == "Results" else BLUE
                ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor="white",
                                       edgecolor=edge, linewidth=1.3))
                ax.text(x, y + 0.13, name, ha="center", va="center", fontsize=name_size, color=DARK)
                ax.text(x, y - 0.12, tools, ha="center", va="center", fontsize=tool_size,
                        color="#555555", linespacing=1.15)
        arrow = dict(arrowstyle="-|>", color=DARK, lw=1.0, shrinkA=0, shrinkB=0)
        for r in range(2):
            for c in range(5):
                (x0, y0), (x1, _) = centers[(r, c)], centers[(r, c + 1)]
                ax.annotate("", xy=(x1 - w / 2, y0), xytext=(x0 + w / 2, y0), arrowprops=arrow)
        # elbow from Split (end of row 1) down and back to Features (start of row 2)
        (xs, ys), (xf, yf) = centers[(0, 5)], centers[(1, 0)]
        mid = (ys - h / 2 + yf + h / 2) / 2
        ax.plot([xs, xs, xf], [ys - h / 2, mid, mid], color=DARK, lw=1.0)
        ax.annotate("", xy=(xf, yf + h / 2), xytext=(xf, mid), arrowprops=arrow)
        ax.set_title("Pipeline from raw accelerometer files to results")

    render("01_pipeline", draw)
    idx.add(1, "01_pipeline",
            "Processing steps of the pipeline, in order. Each box names the stage and the main "
            "PySpark tool used; all stages run on local Spark with Parquet between stages.",
            "pipeline scripts 01 to 14", "none (diagram)")


# 2. Attrition -----------------------------------------------------------------
def fig_attrition():
    s = load.stats()["stages"]
    c, sp = s["04_cleanse"], s["09_split"]
    days = [("Participant-days ingested", c["participant_days_ingested"]),
            ("Days kept (600+ valid wake minutes)", c["participant_days_kept"])]
    people = [("Participants ingested", c["participants_ingested"]),
              ("Participants with any valid day", c["participants_after_cleanse"]),
              ("Participants with 6 valid days (final N)", sp["participants_retained"])]
    table = pd.DataFrame(
        [("participant-days", n, v, v / days[0][1]) for n, v in days] +
        [("participants", n, v, v / people[0][1]) for n, v in people],
        columns=["unit", "step", "count", "share_of_first_step"])
    write_table(table, "pipeline_attrition", "Pipeline attrition (full run)",
                {"share_of_first_step": lambda v: pct(v, 1), "count": thousands})

    def draw(fig, axes, mode):
        for ax, items, unit in [(axes[0], days, "participant-days"), (axes[1], people, "participants")]:
            labels = [n for n, _ in items][::-1]
            values = [v for _, v in items][::-1]
            # bars are drawn bottom-up, so index 0 is the last step (the retained set)
            colors = [BLUE] + [GRAY] * (len(values) - 1)
            bars = ax.barh(labels, values, color=colors, height=0.6)
            first = items[0][1]
            for bar, v in zip(bars, values):
                ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
                        f"{v:,} ({pct(v / first, 1)})", va="center", fontsize="small")
            ax.set_xlim(0, first * 1.45)
            thousands_axis(ax, "x")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel(f"Number of {unit}")
            apply_style(ax, grid="x")
        axes[0].set_title("Data retained at each pipeline step")
        fig.subplots_adjust(hspace=0.6)

    size = {"report": (6.5, 4.0), "slides": (12.0, 6.75)}
    render("02_attrition", draw, nrows=2, ncols=1, size=size,
           gridspec_kw={"height_ratios": [2, 3]})
    idx.add(2, "02_attrition",
            f"Attrition from ingest to the final analysis set. {pct(c['participant_days_kept'] / c['participant_days_ingested'], 1)} "
            f"of participant-days pass the 600 valid wake minute rule, and {sp['participants_retained']:,} participants "
            "keep at least six valid days. Percentages are relative to the first bar in each panel.",
            "results_full/pipeline_stats.json", f"final N = {sp['participants_retained']:,}")


# 3. Valid wake minutes per day ---------------------------------------------------
def fig_valid_wake():
    d = load.cache("day_summary.parquet")
    n_kept, n_drop = int(d["kept"].sum()), int((~d["kept"]).sum())
    bins = np.arange(0, 1441, 20)

    def draw(fig, ax, mode):
        counts, edges = np.histogram(d["n_valid_wake"], bins=bins)
        lefts = edges[:-1]
        colors = [BLUE if left >= 600 else GRAY for left in lefts]
        ax.bar(lefts, counts, width=np.diff(edges), align="edge", color=colors, edgecolor="white",
               linewidth=0.3)
        ax.axvline(600, color=DARK, linestyle="--", linewidth=1.2)
        top = counts.max()
        ax.text(590, top * 0.97, f"dropped: {n_drop:,} days", ha="right", va="top", color=DARK)
        ax.text(610, top * 0.97, f"kept: {n_kept:,} days", ha="left", va="top", color=DARK)
        ax.text(605, top * 0.84, "600-minute threshold", ha="left", va="top", color=DARK,
                fontsize="small")
        ax.set_xlim(0, 1440)
        ax.set_xticks(range(0, 1441, 240))
        ax.set_xlabel("Valid wake minutes in the day (minutes)")
        ax.set_ylabel("Participant-days")
        thousands_axis(ax)
        ax.set_title("Valid wake minutes per participant-day")
        apply_style(ax)

    render("03_valid_wake_minutes", draw)
    idx.add(3, "03_valid_wake_minutes",
            f"Distribution of valid wake minutes over all {len(d):,} ingested participant-days, recomputed from "
            "the full grids with the cleanse rules. Days below 600 minutes (gray) are dropped; "
            f"{n_kept:,} days are kept (blue).",
            "data/parquet grids via figures/cache/day_summary.parquet",
            f"{n_drop:,} days dropped ({pct(n_drop / len(d), 1)})")


# 4. Minute composition --------------------------------------------------------------
def fig_composition():
    d = load.cache("day_summary.parquet")
    cats = [("n_wake", "Wake", BLUE), ("n_sleep", "Sleep", LIGHT_BLUE),
            ("n_nonwear", "Non-wear (masked)", GRAY), ("n_unknown", "Unknown (masked)", "#cfcfcf"),
            ("n_flagged", "Flagged (masked)", ORANGE), ("n_missing", "No wear label", "#5f5f5f")]
    groups = [("All ingested days", d), ("Kept days", d[d["kept"]])]
    shares = {g: df[[c for c, _, _ in cats]].sum() / (len(df) * 1440) for g, df in groups}
    table = pd.DataFrame({"category": [n for _, n, _ in cats],
                          **{g: [shares[g][c] for c, _, _ in cats] for g, _ in groups}})
    write_table(table, "minute_composition", "Share of minutes by wear label (full run)",
                {g: lambda v: pct(v, 2) for g, _ in groups})

    def draw(fig, ax, mode):
        y = np.arange(len(groups))[::-1]
        left = np.zeros(len(groups))
        for col, name, color in cats:
            vals = np.array([shares[g][col] for g, _ in groups])
            ax.barh(y, vals, left=left, color=color, height=0.55, label=name, edgecolor="white", linewidth=0.5)
            for yi, v, l in zip(y, vals, left):
                if v >= 0.05:
                    ax.text(l + v / 2, yi, pct(v, 1), ha="center", va="center",
                            color="white" if color in (BLUE, "#5f5f5f", GRAY) else DARK, fontsize="small")
            left += vals
        ax.set_yticks(y)
        ax.set_yticklabels([g for g, _ in groups])
        ax.set_xlim(0, 1)
        percent_axis(ax, "x", 0)
        ax.set_xlabel("Share of minutes (%)")
        ax.set_title("Minute composition by wear label")
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
        apply_style(ax, grid=None)

    render("04_minute_composition", draw)
    wake = shares["Kept days"]["n_wake"]
    flagged_all = shares["All ingested days"]["n_flagged"]
    idx.add(4, "04_minute_composition",
            "Share of minutes in each wear category, for all ingested days and for kept days. Flagged minutes count "
            "as flagged whatever their wear label; non-wear, unknown and flagged minutes have movement masked. "
            f"Flagged minutes are too rare to see ({pct(flagged_all, 2)} of all ingested minutes).",
            "data/parquet grids via figures/cache/day_summary.parquet",
            f"wake share on kept days = {pct(wake, 1)}")


# 5. Age band by gender -------------------------------------------------------------
def fig_demographics():
    f = load.features_raw()
    g = f[f["role"] == "gallery"]
    counts = g.groupby(["age_band", "gender"]).size().unstack("gender").reindex(
        [b for b, _, _ in load.AGE_BANDS])[load.GENDERS]

    def draw(fig, ax, mode):
        x = np.arange(len(counts))
        w = 0.38
        for i, (gender, color) in enumerate(zip(load.GENDERS, [BLUE, GRAY])):
            bars = ax.bar(x + (i - 0.5) * w, counts[gender], width=w, color=color, label=gender)
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{int(b.get_height()):,}",
                        ha="center", va="bottom", fontsize="x-small" if mode == "report" else "small")
        ax.set_xticks(x)
        ax.set_xticklabels(counts.index)
        ax.set_xlabel("Age band (years)")
        ax.set_ylabel("Participants")
        thousands_axis(ax)
        ax.legend()
        ax.set_title("Participants in the final analysis set by age band and gender")
        apply_style(ax)

    render("05_age_gender", draw)
    idx.add(5, "05_age_gender",
            f"Final analysis set ({len(g):,} participants) by the fixed age bands used in the controls and by "
            "recorded gender.", "data/parquet_features_raw_full",
            f"largest group: {counts.stack().idxmax()[0]} {counts.stack().idxmax()[1]} ({int(counts.stack().max()):,})")


# 6. Population heatmap ---------------------------------------------------------------
def fig_heatmaps():
    ph = load.cache("participant_hour.parquet")
    wide = ph.pivot(index="SEQN", columns="hour", values="mean_movement").reindex(columns=range(24))
    for n, suffix, number in [(100, "", 6), (300, "_300", 6.1)]:
        pick = wide.sample(n=n, random_state=0)
        order = pick.fillna(-np.inf).to_numpy().argmax(axis=1)
        pick = pick.iloc[np.lexsort((pick.mean(axis=1).to_numpy(), order))]
        name = f"06_population_heatmap{suffix}"

        def draw(fig, ax, mode, pick=pick, n=n):
            import matplotlib
            cmap = matplotlib.colormaps[CMAP].copy()
            cmap.set_bad("#dddddd")   # hours with no unmasked minutes on any kept day
            im = ax.imshow(np.ma.masked_invalid(pick.to_numpy()), aspect="auto", cmap=cmap,
                           interpolation="nearest", extent=(0, 24, len(pick), 0))
            ax.set_xticks(range(0, 25, 3))
            ax.set_xlabel("Hour of day")
            ax.set_ylabel(f"Participant ({n:,}, sorted by peak hour)")
            ax.set_yticks([])
            cb = fig.colorbar(im, ax=ax, pad=0.02)
            cb.set_label("Mean movement (log10 MIMS per minute)")
            ax.set_title(f"Hourly movement for {n:,} randomly chosen participants")
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)

        render(name, draw)
        idx.add(number, name,
                f"Mean movement in each clock hour over all kept days for {n:,} randomly chosen participants of the "
                f"final set ({wide.shape[0]:,}), one row each, sorted by the hour of peak movement. Light gray "
                "cells are hours with no unmasked minutes.",
                "data/parquet grids via figures/cache/participant_hour.parquet", f"{n:,} participants shown")


# 7. Example traces ------------------------------------------------------------------
def fig_traces():
    t = load.cache("traces.parquet").sort_values(["SEQN", "minute"])
    people = list(dict.fromkeys(t["SEQN"]))
    labels = "ABCD"

    def draw(fig, axes, mode):
        lw = 0.5 if mode == "report" else 0.8
        for ax, seqn, label in zip(axes.flat, people, labels):
            p = t[t["SEQN"] == seqn]
            hours = (p["minute"].to_numpy() - 1) / 60
            sleep = (p["wearstate"] == 2).to_numpy()
            # shade runs of sleep-labelled minutes
            edges = np.flatnonzero(np.diff(np.r_[0, sleep.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                ax.axvspan(hours[a], hours[b - 1] + 1 / 60, color="#e3e3e3", lw=0, zorder=0)
            ax.plot(hours, p["movement"], color=BLUE, lw=lw)
            day = load.DAY_NAMES[int(p["PAXDAYWM"].iloc[0])]
            ax.set_title(f"Participant {label}, day {int(p['PAXDAYM'].iloc[0])} ({day})", fontsize="medium")
            ax.set_xlim(0, 24)
            ax.set_xticks(range(0, 25, 6))
            apply_style(ax, grid=None)
        for ax in axes[1]:
            ax.set_xlabel("Hour of day")
        for ax in axes[:, 0]:
            ax.set_ylabel("Movement\n(log10 MIMS/min)")
        fig.suptitle("Example single-day movement traces (gray: sleep label, gaps: masked or missing)",
                     x=0.01, ha="left")

    render("07_example_traces", draw, nrows=2, ncols=2, sharey=True)
    idx.add(7, "07_example_traces",
            "Minute-level movement for one kept day of four participants from the final set, chosen by a fixed "
            "hash of the ID. Gray bands are sleep-labelled minutes; gaps are masked or missing minutes "
            "(for example, a recording that starts at midday).",
            "data/parquet grids via figures/cache/traces.parquet", "4 participants, 1,440 minutes each")


# 8. Profile by age band -----------------------------------------------------------
def fig_age_profiles():
    f = load.features_raw()
    cols = load.diurnal_cols()
    person = f.groupby(["SEQN", "age_band"])[cols].mean().reset_index()   # mean of the two halves
    prof = person.groupby("age_band")[cols].mean().reindex([b for b, _, _ in load.AGE_BANDS])
    n_band = person.groupby("age_band").size()
    import matplotlib
    colors = matplotlib.colormaps[CMAP](np.linspace(0, 0.9, len(prof)))

    def draw(fig, ax, mode):
        for (band, row), color in zip(prof.iterrows(), colors):
            ax.plot(load.bin_hours(), row.to_numpy(), color=color, lw=1.4 if mode == "report" else 2.2,
                    label=f"{band} (n = {n_band[band]:,})")
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.set_xlabel("Hour of day (15-minute bins)")
        ax.set_ylabel("Mean movement (log10 MIMS/min)")
        ax.legend(title="Age band (years)", ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
        ax.set_title("Average daily activity profile by age band")
        apply_style(ax)

    render("08_profile_by_age", draw)
    peak = {b: load.bin_hours()[np.nanargmax(r.to_numpy())] for b, r in prof.iterrows()}
    idx.add(8, "08_profile_by_age",
            "Mean movement in each 15-minute clock bin, averaged within age band. Each participant contributes the "
            "mean of their gallery and probe halves (raw Stage 6 diurnal features).",
            "data/parquet_features_raw_full",
            f"peak bin 03-11: {peak['03-11']:.2f} h, 60-80: {peak['60-80']:.2f} h")


# 9. Weekday vs weekend ----------------------------------------------------------------
def fig_weekday():
    w = load.cache("weekday_hour.parquet")
    w["weekend"] = w["PAXDAYWM"].isin([1, 7])
    w["sum"] = w["mean_movement"] * w["n_minutes"]
    prof = (w.groupby(["weekend", "hour"])[["sum", "n_minutes"]].sum()
            .assign(mean=lambda x: x["sum"] / x["n_minutes"])["mean"].unstack("hour"))

    def draw(fig, ax, mode):
        hours = np.arange(24) + 0.5
        lw = 1.6 if mode == "report" else 2.4
        ax.plot(hours, prof.loc[False], color=BLUE, lw=lw, marker="o", ms=3, label="Weekday (Mon to Fri)")
        ax.plot(hours, prof.loc[True], color=GRAY, lw=lw, marker="o", ms=3, label="Weekend (Sat, Sun)")
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Mean movement (log10 MIMS/min)")
        ax.legend()
        ax.set_title("Average daily profile on weekdays and weekends")
        apply_style(ax)

    render("09_weekday_weekend", draw)
    diff = (prof.loc[True] - prof.loc[False])
    idx.add(9, "09_weekday_weekend",
            "Mean movement by clock hour over kept days of the final set, split by day of week (NHANES PAXDAYWM: "
            "1 = Sunday, 7 = Saturday). Hourly means are weighted by the number of unmasked minutes.",
            "data/parquet grids via figures/cache/weekday_hour.parquet",
            f"largest weekend minus weekday gap at hour {int(diff.abs().idxmax())}: {diff[diff.abs().idxmax()]:+.3f}")


def main():
    for fn in [fig_pipeline, fig_attrition, fig_valid_wake, fig_composition, fig_demographics,
               fig_heatmaps, fig_traces, fig_age_profiles, fig_weekday]:
        try:
            fn()
        except FileNotFoundError as e:
            idx.skip(None, fn.__name__, f"missing input: {e}")
    idx.write()


if __name__ == "__main__":
    main()
