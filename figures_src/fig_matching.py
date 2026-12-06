"""Section B: re-identification results (figures 10 to 16)."""
import numpy as np
import pandas as pd

import load
from style import (BLUE, DARK, GRAY, LIGHT_BLUE, ORANGE, Index, apply_style, chance_line, pct,
                   percent_axis, render, thousands_axis, write_table)

idx = Index("b_matching")


def probes():
    return load.results_csv("per_probe_matches")


def bar_chance_marks(ax, xs, chances, width, label_first=True):
    """Short dashed orange segment over each bar at that bar's own chance level."""
    for i, (x, c) in enumerate(zip(xs, chances)):
        ax.hlines(c, x - width / 2, x + width / 2, colors=ORANGE, linestyles="--", linewidth=1.6,
                  label="chance" if (i == 0 and label_first) else None, zorder=3)


# 10. Rank-1 and rank-5 vs chance -----------------------------------------------------
def fig_accuracy_vs_chance():
    m = load.results_csv("match_summary").iloc[0]
    n = int(m["n_probes"])
    vals = [m["rank1_accuracy"], m["rank5_accuracy"]]
    chances = [m["chance"], m["rank5_chance"]]
    counts = [int(m["n_correct"]), int(m["n_rank5_correct"])]
    labels = ["Rank-1", "Rank-5"]
    for scale, name in [("linear", "10_accuracy_vs_chance"), ("log", "10_accuracy_vs_chance_log")]:
        def draw(fig, ax, mode, scale=scale):
            x = np.arange(2)
            bars = ax.bar(x, vals, width=0.5, color=BLUE)
            bar_chance_marks(ax, x, chances, 0.5)
            for b, v, k, c in zip(bars, vals, counts, chances):
                ax.text(b.get_x() + b.get_width() / 2, v * (1.15 if scale == "log" else 1.02) + (0 if scale == "log" else 0.001),
                        f"{pct(v)} ({k:,} of {n:,})\n{v / c:,.0f} times chance", ha="center", va="bottom",
                        fontsize="small")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_yscale(scale)
            if scale == "log":
                ax.set_ylim(min(chances) / 3, max(vals) * 6)
                ax.set_ylabel("Share of probes matched (%, log scale)")
                ax.yaxis.set_major_formatter(__import__("matplotlib").ticker.FuncFormatter(
                    lambda v, _: f"{100 * v:g}%"))
            else:
                ax.set_ylim(0, max(vals) * 1.35)
                ax.set_ylabel("Share of probes matched (%)")
                percent_axis(ax, decimals=0)
            ax.set_xlim(-0.7, 1.7)
            ax.legend(loc="upper left")
            ax.set_title(f"Rank-1 and rank-5 accuracy compared with chance (N = {n:,})"
                         + (", log scale" if scale == "log" else ""))
            apply_style(ax)
        render(name, draw)
    idx.add(10, "10_accuracy_vs_chance",
            f"Share of the {n:,} probes whose true gallery entry is the nearest (rank-1) or among the five nearest "
            "(rank-5) by Euclidean distance on 113 standardized features. Dashed lines show chance (1/N and 5/N). "
            "A log-scale version is 10_accuracy_vs_chance_log.png.",
            "results_full/match_summary.csv",
            f"rank-1 {pct(vals[0])} vs chance {pct(chances[0], 4)}; rank-5 {pct(vals[1])}")


# 11. Sample vs full ------------------------------------------------------------------
def fig_sample_vs_full():
    s, f = load.sample_results(), load.full_results()
    runs = [(f"Sample (N = {s['n']:,})", s), (f"Full (N = {f['n']:,})", f)]

    def draw(fig, axes, mode):
        x = np.arange(2)
        ax = axes[0]
        bars = ax.bar(x, [r["rank1"] for _, r in runs], width=0.5, color=[GRAY, BLUE])
        bar_chance_marks(ax, x, [r["chance"] for _, r in runs], 0.5)
        for b, (_, r) in zip(bars, runs):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), pct(r["rank1"]), ha="center", va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels([n for n, _ in runs])
        ax.set_ylabel("Rank-1 accuracy (%)")
        percent_axis(ax, decimals=0)
        ax.set_ylim(0, max(r["rank1"] for _, r in runs) * 1.25)
        ax.legend(loc="upper right")
        ax.set_title("Rank-1 accuracy")
        apply_style(ax)
        ax = axes[1]
        times = [r["rank1"] / r["chance"] for _, r in runs]
        bars = ax.bar(x, times, width=0.5, color=[GRAY, BLUE])
        for b, t in zip(bars, times):
            ax.text(b.get_x() + b.get_width() / 2, t, f"{t:,.0f}x", ha="center", va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels([n for n, _ in runs])
        ax.set_ylabel("Rank-1 accuracy / chance")
        ax.set_ylim(0, max(times) * 1.2)
        ax.set_title("Times chance")
        apply_style(ax)
        fig.suptitle("Sample and full-population runs compared", x=0.01, ha="left")

    render("11_sample_vs_full", draw, nrows=1, ncols=2)
    idx.add(11, "11_sample_vs_full",
            "Rank-1 accuracy (left) and the same accuracy divided by chance (right) for the sample and the full "
            "population. Raw accuracy falls as the gallery grows, while accuracy relative to chance rises.",
            "data/parquet_match_results (sample), results_full/match_summary.csv",
            f"{s['rank1'] / s['chance']:,.0f}x chance (sample) vs {f['rank1'] / f['chance']:,.0f}x (full)")


# 12. CMC curve --------------------------------------------------------------------------
def fig_cmc():
    p = probes()
    n = len(p)
    ranks = np.sort(p["rank"].to_numpy())
    cmc = lambda ks: np.searchsorted(ranks, ks, side="right") / n

    def draw_linear(fig, ax, mode):
        ks = np.arange(1, 101)
        ax.plot(ks, cmc(ks), color=BLUE, lw=1.8, label="Observed")
        ax.plot(ks, ks / n, color=ORANGE, ls="--", lw=1.4, label="chance (k/N)")
        ax.set_xlim(1, 100)
        ax.set_ylim(0, cmc(100) * 1.1)
        ax.set_xlabel("Rank k (number of top candidates considered)")
        ax.set_ylabel("Probes with true match in top k (%)")
        percent_axis(ax, decimals=0)
        ax.legend(loc="lower right")
        ax.set_title("Cumulative match characteristic, k = 1 to 100")
        apply_style(ax, grid="both")

    def draw_log(fig, ax, mode):
        ks = np.unique(np.round(np.logspace(0, np.log10(n), 400)).astype(int))
        ax.plot(ks, cmc(ks), color=BLUE, lw=1.8, label="Observed")
        ax.plot(ks, ks / n, color=ORANGE, ls="--", lw=1.4, label="chance (k/N)")
        ax.set_xscale("log")
        ax.set_xlim(1, n)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Rank k (log scale)")
        ax.set_ylabel("Probes with true match in top k (%)")
        percent_axis(ax, decimals=0)
        ax.legend(loc="upper left")
        ax.set_title(f"Cumulative match characteristic, k = 1 to {n:,}")
        apply_style(ax, grid="both")

    render("12_cmc_curve", draw_linear)
    render("12_cmc_curve_log", draw_log)
    k_half = int(ranks[int(np.ceil(n / 2)) - 1])
    idx.add(12, "12_cmc_curve",
            "Share of probes whose true gallery entry is within the k nearest candidates, against the chance "
            f"line k/N. 12_cmc_curve_log.png shows k up to N = {n:,} on a log axis.",
            "results_full/per_probe_matches.csv",
            f"top 10: {pct(cmc(10))}, top 100: {pct(cmc(100))} (chance {pct(100 / n)}); median rank {k_half:,}")


# 13. Rank histogram ------------------------------------------------------------------------
def fig_rank_hist():
    p = probes()
    n = len(p)
    edges = np.unique(np.round(np.logspace(0, np.log10(n + 1), 41)).astype(int))
    counts, _ = np.histogram(p["rank"], bins=edges)
    expected = np.diff(edges)   # uniform ranks: each rank value has probability 1/N, times N probes

    def draw(fig, ax, mode):
        ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=BLUE, edgecolor="white", lw=0.3)
        ax.stairs(expected, edges, color=ORANGE, ls="--", lw=1.4, label="chance (uniform ranks)")
        ax.set_xscale("log")
        ax.set_xlim(1, n + 1)
        ax.set_xlabel("Rank of the true gallery entry (log scale)")
        ax.set_ylabel("Probes per bin")
        thousands_axis(ax)
        ax.legend(loc="upper left")
        ax.set_title("Where the true match ranks among all candidates")
        apply_style(ax)

    render("13_rank_histogram", draw)
    top10 = (p["rank"] <= 10).sum()
    idx.add(13, "13_rank_histogram",
            "Histogram of the rank of each probe's true gallery entry, on log-spaced bins. The dashed line is "
            "the count expected if ranks were uniform (no identifying signal).",
            "results_full/per_probe_matches.csv",
            f"{top10:,} probes ({pct(top10 / n)}) rank their true match in the top 10")


# 14. Confidence ratio ------------------------------------------------------------------------
def fig_confidence():
    p = probes().dropna(subset=["confidence_ratio"])
    groups = [("Correct top match", p[p["correct"]], BLUE), ("Incorrect top match", p[~p["correct"]], GRAY)]
    bins = np.linspace(p["confidence_ratio"].min(), 1, 41)

    def draw_hist(fig, ax, mode):
        for name, g, color in groups:
            ax.hist(g["confidence_ratio"], bins=bins, density=True, histtype="stepfilled", alpha=0.45,
                    color=color, label=f"{name} (n = {len(g):,})")
            ax.hist(g["confidence_ratio"], bins=bins, density=True, histtype="step", color=color, lw=1.2)
        ax.set_xlabel("Confidence ratio d1/d2 (lower = clearer winner)")
        ax.set_ylabel("Density")
        ax.legend(loc="upper left")
        ax.set_title("Nearest to second-nearest distance ratio")
        apply_style(ax)

    def draw_box(fig, ax, mode):
        ax.boxplot([g["confidence_ratio"] for _, g, _ in groups], vert=False, widths=0.5,
                   tick_labels=[f"{n}\n(n = {len(g):,})" for n, g, _ in groups],
                   medianprops=dict(color=ORANGE, lw=1.6), flierprops=dict(marker=".", ms=2, alpha=0.4),
                   patch_artist=True, boxprops=dict(facecolor="white", edgecolor=DARK))
        ax.set_xlabel("Confidence ratio d1/d2 (lower = clearer winner)")
        ax.set_title("Confidence ratio by outcome (orange line: median)")
        apply_style(ax, grid="x")

    render("14_confidence_ratio", draw_hist)
    render("14_confidence_ratio_box", draw_box)
    med = {n: g["confidence_ratio"].median() for n, g, _ in groups}
    idx.add(14, "14_confidence_ratio",
            "Distribution of d1/d2 (distance to the nearest gallery entry over distance to the second nearest) "
            "for correct and incorrect top matches, as densities. 14_confidence_ratio_box.png shows the same as box plots.",
            "results_full/per_probe_matches.csv",
            f"median ratio {med['Correct top match']:.3f} (correct) vs {med['Incorrect top match']:.3f} (incorrect)")


# 15. Accuracy vs coverage ---------------------------------------------------------------------
def fig_selective():
    p = probes().sort_values("confidence_ratio", na_position="last")
    n = len(p)
    correct = p["correct"].to_numpy().astype(float)
    kept = np.arange(1, n + 1)
    acc = np.cumsum(correct) / kept
    frac = kept / n
    curve = pd.DataFrame({"fraction_kept": frac, "rank1_accuracy": acc})
    marks = [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]
    rows = [(f, acc[int(np.ceil(f * n)) - 1], int(np.ceil(f * n))) for f in marks]
    write_table(pd.DataFrame(rows, columns=["fraction_kept", "rank1_accuracy", "probes_kept"]),
                "selective_accuracy", "Rank-1 accuracy among the most confident matches (full run)",
                {"fraction_kept": lambda v: pct(v, 0), "rank1_accuracy": lambda v: pct(v, 2),
                 "probes_kept": lambda v: f"{int(v):,}"})

    def draw(fig, ax, mode):
        ax.plot(curve["fraction_kept"], curve["rank1_accuracy"], color=BLUE, lw=1.8)
        chance_line(ax, 1 / n)
        ax.axhline(acc[-1], color=GRAY, ls=":", lw=1.2, label=f"all probes ({pct(acc[-1])})")
        ax.set_xscale("log")
        ax.set_xlim(10 / n, 1)
        ax.set_ylim(0, None)
        ax.set_xlabel("Fraction of probes kept, most confident first (log scale)")
        ax.set_ylabel("Rank-1 accuracy among kept probes (%)")
        percent_axis(ax, decimals=0)
        ax.xaxis.set_major_formatter(__import__("matplotlib").ticker.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
        ax.legend(loc="upper right")
        ax.set_title("Accuracy when keeping only the most confident matches")
        apply_style(ax, grid="both")

    render("15_accuracy_vs_coverage", draw)
    one = rows[0]
    idx.add(15, "15_accuracy_vs_coverage",
            "Probes sorted by d1/d2 from most to least confident; the curve gives rank-1 accuracy among the kept "
            "fraction. An attacker who acts only on confident matches is right far more often than average.",
            "results_full/per_probe_matches.csv",
            f"most confident 1% ({one[2]:,} probes): {pct(one[1])} correct")


# 16. Gallery vs probe profiles ----------------------------------------------------------------
def fig_profiles():
    p = probes()
    f = load.features_raw().set_index(["SEQN", "role"])
    cols = load.diurnal_cols()
    correct = p[p["correct"]].sort_values("confidence_ratio").iloc[0]
    wrong_all = p[~p["correct"]].sort_values("rank")
    wrong = wrong_all.iloc[len(wrong_all) // 2]           # median-rank incorrect probe
    hours = load.bin_hours()

    def hourly(seqn, role):
        return f.loc[(int(seqn), role), cols].to_numpy(dtype=float)

    def draw(fig, axes, mode):
        lw = 1.2 if mode == "report" else 2.0
        ax = axes[0]
        ax.plot(hours, hourly(correct["SEQN"], "gallery"), color=BLUE, lw=lw, label="Own gallery (first 3 days)")
        ax.plot(hours, hourly(correct["SEQN"], "probe"), color=GRAY, lw=lw, label="Probe (last 3 days)")
        ax.set_title(f"Correctly matched (d1/d2 = {correct['confidence_ratio']:.2f})", fontsize="medium")
        ax = axes[1]
        ax.plot(hours, hourly(wrong["SEQN"], "gallery"), color=BLUE, lw=lw)
        ax.plot(hours, hourly(wrong["SEQN"], "probe"), color=GRAY, lw=lw)
        ax.plot(hours, hourly(wrong["matched_SEQN"], "gallery"), color=ORANGE, lw=lw * 0.8, ls="--",
                label="Gallery it was wrongly matched to")
        ax.set_title(f"Incorrectly matched (true match at rank {int(wrong['rank']):,})", fontsize="medium")
        # one shared legend under both panels, so no curve is hidden
        handles = axes[0].get_legend_handles_labels()[0] + axes[1].get_legend_handles_labels()[0]
        fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
        for ax in axes:
            ax.set_xlim(0, 24)
            ax.set_xticks(range(0, 25, 6))
            ax.set_xlabel("Hour of day (15-minute bins)")
            apply_style(ax)
        axes[0].set_ylabel("Mean movement (log10 MIMS/min)")
        fig.suptitle("Daily profiles of the gallery and probe halves for two participants", x=0.01, ha="left")

    render("16_gallery_vs_probe_profiles", draw, nrows=1, ncols=2, sharey=True)
    idx.add(16, "16_gallery_vs_probe_profiles",
            "Raw diurnal features (mean movement per 15-minute bin) for the gallery and probe halves of the most "
            "confidently correct probe (left) and the median-rank incorrect probe (right). Only the 96 diurnal "
            "features are drawn; matching also uses 17 activity and sleep features.",
            "data/parquet_features_raw_full, results_full/per_probe_matches.csv",
            f"left d1/d2 = {correct['confidence_ratio']:.3f}; right true rank = {int(wrong['rank']):,}")


def headline_table():
    s = load.stats()["stages"]
    m = load.results_csv("match_summary").iloc[0]
    f = load.full_results()
    count = lambda v: f"{int(v):,}"
    rate = lambda d: (lambda v: pct(v, d))
    rows = [("Participant-days ingested", s["04_cleanse"]["participant_days_ingested"], count),
            ("Participant-days kept", s["04_cleanse"]["participant_days_kept"], count),
            ("Participants in final set (N)", int(m["n_probes"]), count),
            ("Chance rank-1 (1/N)", m["chance"], rate(4)),
            ("Rank-1 accuracy", m["rank1_accuracy"], rate(2)),
            ("Rank-5 accuracy", m["rank5_accuracy"], rate(2)),
            ("Rank-1 / chance", m["rank1_accuracy"] / m["chance"], lambda v: f"{v:,.0f}"),
            ("Within age-gender group rank-1", f["within_rank1"], rate(2)),
            ("Shuffled-minute rank-1", f["shuffled_rank1"], rate(3)),
            ("Gender AUC, random forest", f["gender_auc_rf"], lambda v: f"{v:.3f}"),
            ("Streaming rank-1", f["streaming_rank1"], rate(2)),
            ("Matching method", m["method"], str)]
    df = pd.DataFrame([(a, b) for a, b, _ in rows], columns=["measure", "value"])
    df["display"] = [fmt(v) for _, v, fmt in rows]
    write_table(df[["measure", "display", "value"]], "headline_results", "Headline results (full run)",
                {"value": lambda v: str(v)})


def main():
    for fn in [fig_accuracy_vs_chance, fig_sample_vs_full, fig_cmc, fig_rank_hist, fig_confidence,
               fig_selective, fig_profiles, headline_table]:
        try:
            fn()
        except FileNotFoundError as e:
            idx.skip(None, fn.__name__, f"missing input: {e}")
    idx.write()


if __name__ == "__main__":
    main()
