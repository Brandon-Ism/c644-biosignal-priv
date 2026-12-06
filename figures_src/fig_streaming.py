"""Section E: Structured Streaming replay (figures 29 to 31)."""
import numpy as np
import pandas as pd

import load
from style import BLUE, GRAY, ORANGE, Index, apply_style, chance_line, pct, percent_axis, render, thousands_axis

idx = Index("e_streaming")


def per_batch():
    b = load.results_csv("streaming_per_batch").sort_values("batch_id")
    b["time"] = pd.to_datetime(b["processing_time"])
    b["elapsed_s"] = (b["time"] - b["time"].iloc[0]).dt.total_seconds()
    b["cumulative"] = b["probes"].cumsum()
    b["gap_s"] = b["elapsed_s"].diff()
    return b


# 29. Cumulative probes --------------------------------------------------------------------------
def fig_cumulative():
    b = per_batch()
    s = load.streaming_summary()

    def draw(fig, ax, mode):
        ax.step(b["elapsed_s"] / 60, b["cumulative"], where="post", color=BLUE, lw=1.8)
        ax.set_xlabel("Minutes since the first micro-batch")
        ax.set_ylabel("Probes matched (cumulative)")
        thousands_axis(ax)
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
        ax.set_title(f"Probes matched as files arrive ({s['nonempty_batches']} micro-batches)")
        apply_style(ax, grid="both")

    render("29_streaming_cumulative", draw)
    minutes = b["elapsed_s"].iloc[-1] / 60
    idx.add(29, "29_streaming_cumulative",
            "Running total of probes matched by the Structured Streaming job, using the processing time of each "
            f"micro-batch. Probe files are dropped into the landing folder {s['files_per_trigger']} at a time.",
            "results_full/streaming_per_batch.csv, results_full/streaming_summary.json",
            f"{int(b['cumulative'].iloc[-1]):,} probes in {minutes:.1f} minutes")


# 30. Batch size and spacing ----------------------------------------------------------------------
def fig_batches():
    b = per_batch()

    def draw(fig, axes, mode):
        ax = axes[0]
        ax.bar(b["batch_id"], b["probes"], color=BLUE, width=0.8)
        ax.set_ylabel("Probes in batch")
        ax.set_title("Probes per micro-batch", fontsize="medium")
        apply_style(ax)
        ax = axes[1]
        ax.plot(b["batch_id"], b["gap_s"], color=GRAY, lw=1.2, marker="o", ms=2.5)
        ax.axhline(b["gap_s"].median(), color=BLUE, ls=":", lw=1.2, label=f"median {b['gap_s'].median():.1f} s")
        ax.set_ylabel("Seconds since\nprevious batch")
        ax.set_xlabel("Micro-batch id")
        ax.set_ylim(0, None)
        ax.legend(loc="upper right")
        ax.set_title("Time between micro-batches", fontsize="medium")
        apply_style(ax)
        fig.suptitle("Micro-batch sizes and spacing", x=0.01, ha="left")

    render("30_streaming_batches", draw, nrows=2, ncols=1, sharex=True)
    idx.add(30, "30_streaming_batches",
            "Number of probes in each micro-batch (top) and the gap between consecutive batch processing times "
            "(bottom). The trigger interval and file drop interval are both 2 seconds.",
            "results_full/streaming_per_batch.csv",
            f"{len(b)} batches, max {int(b['probes'].max())} probes, median gap {b['gap_s'].median():.1f} s")


# 31. Running accuracy ------------------------------------------------------------------------------
def fig_running_accuracy():
    path = load.DATA / "stream_demo_full" / "match_results"
    if not path.exists():
        raise FileNotFoundError(path)
    out = pd.read_parquet(path, columns=["SEQN", "correct", "batch_id"])     # 11,729 rows, one per probe
    agg = out.groupby("batch_id").agg(n=("SEQN", "size"), correct=("correct", "sum")).sort_index()
    agg["running"] = agg["correct"].cumsum() / agg["n"].cumsum()
    s = load.streaming_summary()
    chance = load.full_results()["chance"]

    def draw(fig, ax, mode):
        ax.plot(agg.index, agg["running"], color=BLUE, lw=1.8, label="Streaming, running rank-1")
        ax.axhline(s["batch_rank1"], color=GRAY, ls=":", lw=1.4, label=f"Batch rank-1 ({pct(s['batch_rank1'])})")
        chance_line(ax, chance)
        ax.set_xlabel("Micro-batch id")
        ax.set_ylabel("Rank-1 accuracy so far (%)")
        percent_axis(ax, decimals=1)
        ax.set_ylim(0, max(agg["running"].max(), s["batch_rank1"]) * 1.3)
        ax.legend(loc="upper right")
        ax.set_title("Streaming rank-1 accuracy as batches arrive")
        apply_style(ax)

    render("31_streaming_running_accuracy", draw)
    idx.add(31, "31_streaming_running_accuracy",
            "Cumulative rank-1 accuracy of the streamed matches after each micro-batch. It converges exactly to the "
            f"batch result: {s['disagreements']} of {s['probes_processed']:,} probes differ from Stage 7.",
            "data/stream_demo_full/match_results, results_full/streaming_summary.json",
            f"final streaming {pct(agg['running'].iloc[-1])} = batch {pct(s['batch_rank1'])}")


def main():
    for fn in [fig_cumulative, fig_batches, fig_running_accuracy]:
        try:
            fn()
        except FileNotFoundError as e:
            idx.skip(None, fn.__name__, f"missing input: {e}")
    idx.write()


if __name__ == "__main__":
    main()
