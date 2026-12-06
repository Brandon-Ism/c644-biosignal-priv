"""Section D: MLlib results (figures 23 to 28)."""
import numpy as np
import pandas as pd

import load
from style import (BLUE, CMAP, DARK, GRAY, LIGHT_BLUE, ORANGE, Index, apply_style, pct, percent_axis,
                   render, write_table)

idx = Index("d_mllib")
MODEL_NAMES = {"training_majority": "Majority baseline", "logistic_regression": "Logistic regression",
               "random_forest": "Random forest"}
MODEL_COLORS = {"training_majority": GRAY, "logistic_regression": LIGHT_BLUE, "random_forest": BLUE}
CLASS = {0.0: "Female", 1.0: "Male"}          # 13_mllib labels: Female = 0, Male = 1


# 23. Classifier metrics ------------------------------------------------------------------------
def fig_gender_metrics():
    g = load.results_csv("mllib_gender_metrics").set_index("model").loc[list(MODEL_NAMES)]
    metrics = [("accuracy", "Accuracy"), ("f1_weighted", "Weighted F1"), ("auc", "ROC AUC")]
    table = g[["train_participants", "test_participants", "accuracy", "precision_weighted",
               "recall_weighted", "f1_weighted", "auc"]].reset_index()
    table["model"] = table["model"].map(MODEL_NAMES)
    write_table(table, "mllib_gender_metrics", "Gender prediction on held-out participants (full run)",
                {c: (lambda v: f"{v:.3f}") for c in ["accuracy", "precision_weighted", "recall_weighted",
                                                    "f1_weighted", "auc"]} |
                {"train_participants": lambda v: f"{int(v):,}", "test_participants": lambda v: f"{int(v):,}"})

    def draw(fig, ax, mode):
        x = np.arange(len(metrics))
        w = 0.26
        for i, model in enumerate(MODEL_NAMES):
            vals = [g.loc[model, m] for m, _ in metrics]
            bars = ax.bar(x + (i - 1) * w, vals, width=w, color=MODEL_COLORS[model], label=MODEL_NAMES[model])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom",
                        fontsize="x-small" if mode == "report" else "small")
        ax.axhline(0.5, color=DARK, lw=0.8, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in metrics])
        ax.set_ylim(0, 0.8)
        ax.set_ylabel("Score (0 to 1)")
        ax.legend(loc="upper left", ncol=3)
        ax.set_title(f"Predicting recorded gender from activity features "
                     f"(test set: {int(g['test_participants'].iloc[0]):,} participants)")
        apply_style(ax)

    render("23_gender_metrics", draw)
    rf = g.loc["random_forest"]
    idx.add(23, "23_gender_metrics",
            "Accuracy, support-weighted F1 and ROC AUC for predicting recorded gender from the 113 features of one "
            "gallery half per participant, with an 80/20 participant split and preprocessing fitted on training "
            "participants only. The majority baseline always predicts the training majority class; the dotted line marks 0.5.",
            "results_full/mllib_gender_metrics.csv",
            f"random forest accuracy {rf['accuracy']:.3f}, AUC {rf['auc']:.3f}")


# 24. Confusion matrices ---------------------------------------------------------------------
def fig_confusion():
    c = load.results_csv("mllib_gender_confusion")
    models = ["logistic_regression", "random_forest"]

    def matrix(model):
        m = c[c["model"] == model].pivot(index="label", columns="prediction", values="n_participants")
        return m.reindex(index=[0.0, 1.0], columns=[0.0, 1.0]).fillna(0).to_numpy()

    def draw(fig, axes, mode):
        for ax, model in zip(axes, models):
            m = matrix(model)
            rows = m / m.sum(axis=1, keepdims=True)
            ax.imshow(rows, cmap=CMAP, vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{int(m[i, j]):,}\n{pct(rows[i, j], 1)}", ha="center", va="center",
                            color="white" if rows[i, j] < 0.6 else DARK)
            ax.set_xticks([0, 1])
            ax.set_xticklabels([CLASS[0.0], CLASS[1.0]])
            ax.set_yticks([0, 1])
            ax.set_yticklabels([CLASS[0.0], CLASS[1.0]])
            ax.set_xlabel("Predicted gender")
            ax.set_title(MODEL_NAMES[model], fontsize="medium")
        axes[0].set_ylabel("Recorded gender")
        fig.suptitle("Confusion matrices on held-out participants (count and row %)", x=0.01, ha="left")

    render("24_confusion_matrices", draw, nrows=1, ncols=2)
    rf = matrix("random_forest")
    idx.add(24, "24_confusion_matrices",
            "Counts of held-out participants by recorded and predicted gender; percentages are within each "
            "recorded class (row), and cell shading follows the row percentage.",
            "results_full/mllib_gender_confusion.csv",
            f"random forest correct: {int(rf[0, 0]):,} female, {int(rf[1, 1]):,} male of {int(rf.sum()):,}")


# 25. ROC curves -----------------------------------------------------------------------------------
def roc(labels, scores):
    """ROC points over every distinct score threshold (ties handled together)."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[distinct]
    fp = np.cumsum(1 - y)[distinct]
    tpr = np.r_[0, tp / y.sum()]
    fpr = np.r_[0, fp / (1 - y).sum()]
    return fpr, tpr, np.trapezoid(tpr, fpr)


def fig_roc():
    path = load.DATA / "parquet_mllib_full" / "gender_predictions"
    if not path.exists():
        raise FileNotFoundError(path)
    p = pd.read_parquet(path)       # one row per held-out participant and model (small)
    if "score" not in p.columns:
        raise FileNotFoundError("gender_predictions has no score column")
    metrics = load.results_csv("mllib_gender_metrics").set_index("model")
    curves = {}
    for model in ["logistic_regression", "random_forest"]:
        d = p[p["model"] == model]
        curves[model] = roc(d["label"].to_numpy(), d["score"].to_numpy())
        if abs(curves[model][2] - metrics.loc[model, "auc"]) > 1e-6:
            raise ValueError(f"recomputed AUC for {model} differs from the stored value")

    def draw(fig, ax, mode):
        for model, (fpr, tpr, auc) in curves.items():
            ax.plot(fpr, tpr, color=MODEL_COLORS[model], lw=1.8,
                    label=f"{MODEL_NAMES[model]} (AUC = {metrics.loc[model, 'auc']:.3f})")
        ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1, label="No skill (AUC = 0.5)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("False positive rate (females predicted male)")
        ax.set_ylabel("True positive rate (males\npredicted male)")
        ax.legend(loc="lower right")
        ax.set_title("ROC curves for gender prediction")
        apply_style(ax, grid="both")

    render("25_roc_curves", draw)
    idx.add(25, "25_roc_curves",
            "ROC curves from the predicted probability of the male class for each held-out participant. AUC values "
            "recomputed from these scores match the stored metrics.",
            "data/parquet_mllib_full/gender_predictions, results_full/mllib_gender_metrics.csv",
            f"AUC {metrics.loc['logistic_regression', 'auc']:.3f} (logistic) and "
            f"{metrics.loc['random_forest', 'auc']:.3f} (forest)")


# 26. Feature importances ----------------------------------------------------------------------------
def feature_label(name):
    if name.startswith("diurnal_"):
        k = int(name.split("_")[1])
        return f"{name} ({k // 4:02d}:{15 * (k % 4):02d})"
    return name


def feature_group(name):
    return "Diurnal (96)" if name.startswith("diurnal_") else (
        "Activity (9)" if name.startswith("activity_") else "Sleep (8)")


def fig_importances():
    imp = load.cache("rf_importances.csv").sort_values("importance", ascending=False)
    top = imp.head(20).iloc[::-1]
    imp["group"] = imp["feature"].map(feature_group)
    groups = imp.groupby("group")["importance"].agg(["sum", "count"]).loc[
        ["Diurnal (96)", "Activity (9)", "Sleep (8)"]]
    write_table(imp.assign(rank=np.arange(1, len(imp) + 1))[["rank", "feature", "group", "importance"]].head(20),
                "rf_top20_importances", "Random forest top 20 feature importances (full run)",
                {"importance": lambda v: f"{v:.4f}"})

    def draw_top(fig, ax, mode):
        colors = [BLUE if f.startswith("diurnal_") else (LIGHT_BLUE if f.startswith("activity_") else GRAY)
                  for f in top["feature"]]
        ax.barh([feature_label(f) for f in top["feature"]], top["importance"], color=colors, height=0.7)
        ax.set_xlabel("Importance (mean impurity decrease, sums to 1)")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=BLUE, label="Diurnal bin (start time)"),
                           Patch(color=LIGHT_BLUE, label="Activity statistic"),
                           Patch(color=GRAY, label="Sleep timing")], loc="lower right")
        ax.set_title("Top 20 random forest feature importances (gender)")
        apply_style(ax, grid="x")
        ax.tick_params(axis="y", labelsize="small")

    def draw_groups(fig, ax, mode):
        bars = ax.bar(groups.index, groups["sum"], color=[BLUE, LIGHT_BLUE, GRAY], width=0.55)
        for b, (name, r) in zip(bars, groups.iterrows()):
            ax.text(b.get_x() + b.get_width() / 2, r["sum"],
                    f"{r['sum']:.2f} total\n{r['sum'] / r['count']:.4f} per feature", ha="center", va="bottom",
                    fontsize="small")
        ax.set_ylim(0, groups["sum"].max() * 1.25)
        ax.set_xlabel("Feature group (number of features)")
        ax.set_ylabel("Summed importance")
        ax.set_title("Random forest importance by feature group")
        apply_style(ax)

    size = {"report": (6.5, 5.0), "slides": (12.0, 6.75)}
    render("26_rf_feature_importance", draw_top, size=size)
    render("26_rf_importance_by_group", draw_groups)
    t = imp.iloc[0]
    idx.add(26, "26_rf_feature_importance",
            "The 20 most important of the 113 features in the gender random forest, mapped from vector index to "
            "the Stage 6 feature order. Diurnal labels give the start of the 15-minute bin. "
            "26_rf_importance_by_group.png sums importance by feature group.",
            "mllib_models_full/random_forest, parquet_features_parameters_full (via figures/cache/rf_importances.csv)",
            f"top feature {t['feature']} ({t['importance']:.4f}); activity group total "
            f"{groups.loc['Activity (9)', 'sum']:.2f}")


# 27 and 28. Exact vs LSH --------------------------------------------------------------------------------
def lsh_table():
    m = load.results_csv("mllib_matching_metrics").copy()
    m["name"] = m.apply(lambda r: "Exact 1-NN" if r["model"] == "exact_1nn"
                        else f"LSH (bucket {r['bucket_length']:g}, {int(r['hash_tables'])} tables)", axis=1)
    return m.sort_values("total_seconds").reset_index(drop=True)


def fig_lsh_accuracy_time():
    m = lsh_table()
    write_table(m[["name", "rank1_accuracy", "exact_neighbor_agreement", "candidate_pairs", "mean_candidates",
                   "total_seconds", "speedup_vs_exact"]], "lsh_vs_exact", "Exact and LSH matching (full run)",
                {"rank1_accuracy": lambda v: pct(v, 2), "exact_neighbor_agreement": lambda v: pct(v, 1),
                 "candidate_pairs": lambda v: f"{int(v):,}", "mean_candidates": lambda v: f"{v:,.0f}",
                 "total_seconds": lambda v: f"{v:.1f}", "speedup_vs_exact": lambda v: f"{v:.2f}"})
    colors = [BLUE if n == "Exact 1-NN" else GRAY for n in m["name"]]

    def draw(fig, axes, mode):
        for ax, col, label, fmt in [(axes[0], "rank1_accuracy", "Rank-1 accuracy (%)", lambda v: pct(v)),
                                    (axes[1], "total_seconds", "Wall-clock time (seconds)", lambda v: f"{v:.0f} s")]:
            bars = ax.barh(m["name"], m[col], color=colors, height=0.55)
            for b, v in zip(bars, m[col]):
                ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt(v), va="center", fontsize="small")
            ax.set_xlabel(label)
            ax.set_xlim(0, m[col].max() * 1.3)
            apply_style(ax, grid="x")
        percent_axis(axes[0], "x", 1)
        axes[1].set_yticklabels([])
        fig.suptitle("Exact and approximate (LSH) nearest-neighbor matching", x=0.01, ha="left")

    render("27_exact_vs_lsh", draw, nrows=1, ncols=2)
    e = m[m["model"] == "exact_1nn"].iloc[0]
    best = m[m["model"] != "exact_1nn"].sort_values("rank1_accuracy").iloc[-1]
    idx.add(27, "27_exact_vs_lsh",
            "Rank-1 accuracy (left) and total time including hashing (right) for exact matching and two fixed LSH "
            "settings over the same probes and gallery. On this single machine, LSH is not faster than the "
            "broadcast exact search.",
            "results_full/mllib_matching_metrics.csv",
            f"exact {pct(e['rank1_accuracy'])} in {e['total_seconds']:.0f} s; best LSH "
            f"{pct(best['rank1_accuracy'])} in {best['total_seconds']:.0f} s")


def fig_lsh_candidates():
    m = lsh_table()

    def draw(fig, ax, mode):
        ms = 8 if mode == "report" else 13
        for _, r in m.iterrows():
            color = BLUE if r["model"] == "exact_1nn" else GRAY
            ax.plot(r["mean_candidates"], r["exact_neighbor_agreement"], "o", color=color, ms=ms)
            ax.annotate(f"{r['name']}\n{r['mean_candidates']:,.0f} candidates, {pct(r['exact_neighbor_agreement'], 1)}",
                        (r["mean_candidates"], r["exact_neighbor_agreement"]), textcoords="offset points",
                        xytext=(-12, 0) if r["model"] == "exact_1nn" else (0, -14 if mode == "report" else -22),
                        ha="right" if r["model"] == "exact_1nn" else "center",
                        va="center" if r["model"] == "exact_1nn" else "top", fontsize="small")
        n = int(m["n_probes"].iloc[0])
        ax.set_xlim(0, n * 1.15)
        ax.set_ylim(0.4, 1.03)
        ax.set_xlabel(f"Mean gallery candidates compared per probe (of {n:,})")
        ax.set_ylabel("Agreement with exact nearest neighbor (%)")
        percent_axis(ax, decimals=0)
        ax.xaxis.set_major_formatter(__import__("matplotlib").ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_title("LSH candidate set size and agreement with exact search")
        apply_style(ax, grid="both")

    render("28_lsh_candidates_vs_agreement", draw)
    lsh = m[m["model"] != "exact_1nn"]
    idx.add(28, "28_lsh_candidates_vs_agreement",
            "Average number of gallery entries each probe is compared with, against the share of probes whose LSH "
            "nearest neighbor is the same as the exact one. More candidates buy more agreement.",
            "results_full/mllib_matching_metrics.csv",
            "; ".join(f"{r['name']}: {r['mean_candidates']:,.0f} candidates, {pct(r['exact_neighbor_agreement'], 1)}"
                      for _, r in lsh.iterrows()))


def main():
    for fn in [fig_gender_metrics, fig_confusion, fig_roc, fig_importances, fig_lsh_accuracy_time,
               fig_lsh_candidates]:
        try:
            fn()
        except FileNotFoundError as e:
            idx.skip(None, fn.__name__, f"missing input: {e}")
    idx.write()


if __name__ == "__main__":
    main()
