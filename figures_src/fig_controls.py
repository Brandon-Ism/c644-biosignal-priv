"""Section C: control experiments (figures 17 to 22)."""
import numpy as np
import pandas as pd

import load
from style import (BLUE, DARK, GRAY, LIGHT_BLUE, ORANGE, Index, apply_style, chance_line, pct,
                   percent_axis, render, write_table)
from fig_matching import bar_chance_marks

idx = Index("c_controls")


def strata():
    s = load.results_csv("controls_strata")
    order = [b for b, _, _ in load.AGE_BANDS]
    s["age_band"] = pd.Categorical(s["age_band"], order, ordered=True)
    return s.sort_values(["age_band", "gender"]).reset_index(drop=True)


def band_trend(s):
    """Pooled within-group accuracy per age band, and a plain description of the trend."""
    pooled = s.groupby("age_band", observed=True).apply(
        lambda g: g["n_correct"].sum() / g["n_probes"].sum(), include_groups=False)
    dips = [b for prev, b in zip(pooled.index[:-1], pooled.index[1:]) if pooled[b] < pooled[prev]]
    text = (f"Pooled over gender, within-group accuracy goes from {pct(pooled.iloc[0], 1)} at {pooled.index[0]} "
            f"to {pct(pooled.iloc[-1], 1)} at {pooled.index[-1]}")
    text += (f", rising with age except for a small dip at {', '.join(dips)}." if dips else ", rising at every step.")
    return pooled, text


# 17. Controls summary ---------------------------------------------------------------------
def fig_summary():
    o = load.results_csv("controls_overview").set_index("control")
    runs = load.results_csv("controls_runs")
    splits = runs[runs["experiment"] == "alternative_split"]["rank1_accuracy"]
    rows = [("Baseline", o.loc["baseline", "rank1_min"], None, o.loc["baseline", "chance"]),
            ("Within age and\ngender group", o.loc["within_stratum", "rank1_min"], None,
             o.loc["within_stratum", "chance"]),
            ("Shuffled probe\nminutes", o.loc["shuffled_probe", "rank1_min"], None, o.loc["shuffled_probe", "chance"]),
            (f"Alternative splits\n(mean of {len(splits)})", splits.mean(),
             (splits.mean() - o.loc["split_stability", "rank1_min"], o.loc["split_stability", "rank1_max"] - splits.mean()),
             o.loc["split_stability", "chance"])]
    keys = ["baseline", "within_stratum", "shuffled_probe", "split_stability"]
    table = pd.DataFrame([(r[0].replace("\n", " "), r[1], o.loc[k, "rank1_min"], o.loc[k, "rank1_max"], r[3])
                          for k, r in zip(keys, rows)],
                         columns=["control", "rank1_shown", "rank1_min", "rank1_max", "chance"])
    table["times_chance"] = table["rank1_shown"] / table["chance"]
    write_table(table, "controls", "Control experiments (full run)",
                {c: (lambda v: pct(v, 3)) for c in ["rank1_shown", "rank1_min", "rank1_max", "chance"]} |
                {"times_chance": lambda v: f"{v:,.0f}"})

    def draw(fig, ax, mode):
        x = np.arange(len(rows))
        vals = [r[1] for r in rows]
        colors = [BLUE, BLUE, GRAY, BLUE]
        bars = ax.bar(x, vals, width=0.55, color=colors)
        err = rows[3][2]
        ax.errorbar(x[3], vals[3], yerr=[[err[0]], [err[1]]], color=DARK, capsize=6, lw=1.2)
        bar_chance_marks(ax, x, [r[3] for r in rows], 0.55)
        for b, (_, v, e, _) in zip(bars, rows):
            top = v + (e[1] if e else 0)
            label = pct(v) if not e else f"{pct(v)}\n({pct(v - e[0])} to {pct(v + e[1])})"
            ax.text(b.get_x() + b.get_width() / 2, top, label, ha="center", va="bottom", fontsize="small")
        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in rows])
        ax.set_ylabel("Rank-1 accuracy (%)")
        percent_axis(ax, decimals=0)
        ax.set_ylim(0, max(vals) * 1.3)
        ax.legend(loc="upper right")
        ax.set_title("Rank-1 accuracy under each control, with its own chance level")
        apply_style(ax)

    render("17_controls_summary", draw)
    idx.add(17, "17_controls_summary",
            "Rank-1 accuracy for the baseline, matching only within the same age band and gender, after shuffling "
            "the probe's minutes across its three days, and for three random 3 + 3 day splits (error bar: min to "
            "max). Dashed orange marks show each control's chance level; within-group chance is higher because "
            "each probe has fewer candidates.",
            "results_full/controls_overview.csv, results_full/controls_runs.csv",
            f"baseline {pct(rows[0][1])}, within group {pct(rows[1][1])}, shuffled {pct(rows[2][1], 3)}")


# 18 and 19. Per-stratum accuracy and times chance -----------------------------------------------
def grouped_strata(name, column, ylabel, title, number, caption, key, as_pct=True, chance=False):
    s = strata()
    bands = [b for b, _, _ in load.AGE_BANDS]

    def draw(fig, ax, mode):
        x = np.arange(len(bands))
        w = 0.38
        for i, (gender, color) in enumerate(zip(load.GENDERS, [BLUE, GRAY])):
            g = s[s["gender"] == gender].set_index("age_band").reindex(bands)
            pos = x + (i - 0.5) * w
            ax.bar(pos, g[column], width=w, color=color, label=gender)
            if chance:
                bar_chance_marks(ax, pos, g["chance"], w, label_first=(i == 0))
        ax.set_xticks(x)
        ax.set_xticklabels(bands)
        ax.set_xlabel("Age band (years)")
        ax.set_ylabel(ylabel)
        if as_pct:
            percent_axis(ax, decimals=0)
        ax.legend(loc="upper left")
        ax.set_title(title)
        apply_style(ax)

    render(name, draw)
    idx.add(number, name, caption, "results_full/controls_strata.csv", key)


def fig_strata():
    s = strata()
    pooled, trend = band_trend(s)
    write_table(s[["age_band", "gender", "n_probes", "n_correct", "rank1_accuracy", "unrestricted_rank1",
                   "chance", "accuracy_over_chance"]].astype({"age_band": str}),
                "per_stratum", "Within age-gender group matching (full run)",
                {"rank1_accuracy": lambda v: pct(v, 2), "unrestricted_rank1": lambda v: pct(v, 2),
                 "chance": lambda v: pct(v, 3), "accuracy_over_chance": lambda v: f"{v:,.0f}",
                 "n_probes": lambda v: f"{int(v):,}", "n_correct": lambda v: f"{int(v):,}"})
    best = s.loc[s["rank1_accuracy"].idxmax()]
    grouped_strata("18_within_group_accuracy", "rank1_accuracy", "Rank-1 accuracy within group (%)",
                   "Within-group rank-1 accuracy by age band and gender", 18,
                   "Rank-1 accuracy when each probe is compared only with gallery entries of the same age band and "
                   f"gender; dashed marks show each group's chance (1 / group size). {trend}",
                   f"highest: {best['age_band']} {best['gender']} {pct(best['rank1_accuracy'])}", chance=True)
    top = s.loc[s["accuracy_over_chance"].idxmax()]
    grouped_strata("19_times_chance_by_group", "accuracy_over_chance", "Rank-1 accuracy / chance",
                   "Within-group accuracy relative to chance", 19,
                   "Within-group rank-1 accuracy divided by that group's chance level. Because chance is 1 / group "
                   "size and every probe has its true match in its group, this equals the number of correct matches.",
                   f"highest: {top['age_band']} {top['gender']} {top['accuracy_over_chance']:,.0f}x", as_pct=False)


# 20. Unrestricted vs within group ---------------------------------------------------------------
def fig_paired():
    s = strata()
    labels = [f"{b} {g}" for b, g in zip(s["age_band"], s["gender"])]

    def draw(fig, ax, mode):
        y = np.arange(len(s))[::-1]
        ms = 5 if mode == "report" else 9
        for yi, a, b in zip(y, s["unrestricted_rank1"], s["rank1_accuracy"]):
            ax.plot([a, b], [yi, yi], color=GRAY, lw=1, zorder=1)
        ax.scatter(s["unrestricted_rank1"], y, color=GRAY, s=ms ** 2, label="Unrestricted (all candidates)", zorder=2)
        ax.scatter(s["rank1_accuracy"], y, color=BLUE, s=ms ** 2, label="Within age-gender group", zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Rank-1 accuracy (%)")
        percent_axis(ax, "x", 0)
        ax.set_xlim(0, None)
        ax.legend(loc="upper right")
        ax.set_title("Unrestricted and within-group accuracy for each group")
        apply_style(ax, grid="x")

    render("20_unrestricted_vs_within", draw)
    ratio = (s["rank1_accuracy"] / s["unrestricted_rank1"]).median()
    idx.add(20, "20_unrestricted_vs_within",
            "For the probes in each age-gender group, rank-1 accuracy against the whole gallery (gray) and against "
            "their own group only (blue). Restricting candidates to the right demographic group raises accuracy in "
            "every group.", "results_full/controls_strata.csv",
            f"median within / unrestricted ratio {ratio:.1f}")


# 21. Split stability ---------------------------------------------------------------------------
def fig_split_stability():
    runs = load.results_csv("controls_runs")
    base = runs[runs["experiment"] == "baseline"].iloc[0]
    alt = runs[runs["experiment"] == "alternative_split"].sort_values("seed")
    labels = ["Baseline\n(first 3 / last 3)"] + [f"Random split\nseed {int(s)}" for s in alt["seed"]]
    vals = [base["rank1_accuracy"]] + list(alt["rank1_accuracy"])
    counts = [base["n_correct"]] + list(alt["n_correct"])

    def draw(fig, ax, mode):
        x = np.arange(len(vals))
        ms = 7 if mode == "report" else 12
        ax.plot(x[:1], vals[:1], "o", color=BLUE, ms=ms)
        ax.plot(x[1:], vals[1:], "o", color=GRAY, ms=ms)
        ax.axhline(vals[0], color=BLUE, ls=":", lw=1.2, label="baseline")
        chance_line(ax, base["chance"])
        for xi, v, k in zip(x, vals, counts):
            ax.text(xi, v * 1.04, f"{pct(v)}\n({int(k):,})", ha="center", va="bottom", fontsize="small")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, len(vals) - 0.5)
        ax.set_ylim(0, max(vals) * 1.3)
        ax.set_ylabel("Rank-1 accuracy (%)")
        percent_axis(ax, decimals=0)
        ax.legend(loc="lower right")
        ax.set_title("Rank-1 accuracy for the baseline and three random day splits")
        apply_style(ax)

    render("21_split_stability", draw)
    idx.add(21, "21_split_stability",
            "The same six days per participant assigned to gallery and probe in four ways: chronologically "
            "(baseline) and by three seeded random 3 + 3 splits, each refitting imputation and scaling. Labels give "
            "accuracy and the number of correct matches.",
            "results_full/controls_runs.csv",
            f"random splits {pct(min(vals[1:]))} to {pct(max(vals[1:]))} vs baseline {pct(vals[0])}")


# 22. Shuffle test ----------------------------------------------------------------------------------
def fig_shuffle():
    runs = load.results_csv("controls_runs").set_index("experiment")
    rows = [("Original probe minutes", runs.loc["baseline"], BLUE),
            ("Minutes shuffled across\nthe 3 probe days", runs.loc["shuffled_probe"], GRAY)]

    def draw(fig, ax, mode):
        x = np.arange(2)
        bars = ax.bar(x, [r["rank1_accuracy"] for _, r, _ in rows], width=0.5, color=[c for _, _, c in rows])
        chance_line(ax, rows[0][1]["chance"])
        for b, (_, r, _) in zip(bars, rows):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{pct(r['rank1_accuracy'], 3)}\n({int(r['n_correct']):,} of {int(r['n_probes']):,})",
                    ha="center", va="bottom", fontsize="small")
        ax.set_xticks(x)
        ax.set_xticklabels([n for n, _, _ in rows])
        ax.set_ylabel("Rank-1 accuracy (%)")
        ax.set_ylim(0, rows[0][1]["rank1_accuracy"] * 1.3)
        percent_axis(ax, decimals=1)
        ax.legend(loc="upper right")
        ax.set_title("Effect of shuffling probe minutes on rank-1 accuracy")
        apply_style(ax)

    render("22_shuffle_test", draw)
    b, sh = rows[0][1], rows[1][1]
    idx.add(22, "22_shuffle_test",
            "Shuffling each probe's minute records across its three days keeps every value but destroys timing. "
            "Gallery features and scaling are unchanged. Accuracy falls close to chance, so the signal is in when "
            "activity happens, not only in how much.",
            "results_full/controls_runs.csv",
            f"{pct(b['rank1_accuracy'])} to {pct(sh['rank1_accuracy'], 3)} (chance {pct(b['chance'], 4)})")


def main():
    for fn in [fig_summary, fig_strata, fig_paired, fig_split_stability, fig_shuffle]:
        try:
            fn()
        except FileNotFoundError as e:
            idx.skip(None, fn.__name__, f"missing input: {e}")
    idx.write()


if __name__ == "__main__":
    main()
