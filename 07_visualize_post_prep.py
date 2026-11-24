#   fig_attrition.png          - participant-days before vs after cleaning
#   fig_trace.png              - one participant's cleaned 24-hour activity trace
#   fig_population_heatmap.png - many participants' daily rhythms (cleaned)
#   fig_pipeline.png           - the Stage 1-3 pipeline diagram (no data needed)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

spark = (SparkSession.builder
    .appName("visualize")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.local.dir", "/home/coder/biosig-priv/spark-tmp")
    .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

SAMPLE_DIR = "file:///home/coder/biosig-priv/data/parquet_sample"
CLEAN_DIR  = "file:///home/coder/biosig-priv/data/parquet_clean"
OUT_DIR    = "/home/coder/biosig-priv/figs"

# Read the cleaned data once; reused by three of the figures.
clean = spark.read.parquet(CLEAN_DIR)

# FIGURE 1 - Cleaning attrition: participant-days before vs after
before = (spark.read.parquet(f"{SAMPLE_DIR}/movement")
    .select("SEQN", "PAXDAYM").distinct().count())
after = clean.select("SEQN", "PAXDAYM").distinct().count()

dropped_pct = round(100 * (before - after) / before, 1)
print(f"Before: {before}   After: {after}   Dropped: {dropped_pct}%")

fig, ax = plt.subplots(figsize=(6, 5))
bars = ax.bar(["Before cleaning", "After cleaning"], [before, after],
              color=["#9aa0a6", "#4c78a8"], width=0.6)
ax.set_ylabel("Participant-days")
ax.set_title(f"Data cleaning removed {dropped_pct}% of participant-days\n"
             f"(insufficient wear time)")
for b, v in zip(bars, [before, after]):
    ax.text(b.get_x() + b.get_width()/2, v, f"{v:,}", ha="center", va="bottom")
ax.margins(y=0.15)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig_attrition.png", dpi=150)
plt.close()
print("Wrote fig_attrition.png")

# FIGURE 2 - One participant's cleaned 24-hour activity trace
pick = (clean.groupBy("SEQN", "PAXDAYM")
    .agg(F.sum(F.col("valid_wake").cast("int")).alias("n_valid"))
    .orderBy(F.desc("n_valid"))
    .limit(1)
    .collect()[0])
seqn, day = pick["SEQN"], pick["PAXDAYM"]
print(f"Plotting SEQN={seqn}, day={day}, valid wake minutes={pick['n_valid']}")

day_pd = (clean
    .filter((F.col("SEQN") == seqn) & (F.col("PAXDAYM") == day))
    .select("minute", "movement")
    .orderBy("minute")
    .toPandas())
day_pd["hour"] = day_pd["minute"] / 60.0

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(day_pd["hour"], day_pd["movement"], linewidth=0.7, color="#4c78a8")
ax.set_xlim(0, 24)
ax.set_xticks(range(0, 25, 3))
ax.set_xlabel("Hour of day")
ax.set_ylabel("Movement (MIMS units)")
ax.set_title("One participant's daily activity rhythm\n"
             "(gaps are masked sleep / non-wear minutes)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig_trace.png", dpi=150)
plt.close()
print("Wrote fig_trace.png")


# FIGURE 3 - Population heatmap: many participants' daily rhythm

def fig_population_heatmap(clean, out_dir, n_participants=50):
    """Rows = participants, cols = hour of day, color = mean cleaned activity."""

    # Mean movement per (participant, hour). F.avg ignores nulls, so masked
    # minutes (non-wear/unknown/flagged) simply drop out of the average.
    hourly = (clean
        .withColumn("hour", ((F.col("minute") - 1) / 60).cast("int"))
        .groupBy("SEQN", "hour")
        .agg(F.avg("movement").alias("mean_mov")))

    # Keep participants with the most valid data, so rows aren't sparse.
    top = (clean.groupBy("SEQN")
        .agg(F.sum(F.col("valid_wake").cast("int")).alias("nv"))
        .orderBy(F.desc("nv"))
        .limit(n_participants))
    hourly = hourly.join(top.select("SEQN"), on="SEQN", how="inner")

    # Pull the small result to pandas and pivot into a participants x 24 matrix.
    pdf = hourly.toPandas()
    mat = pdf.pivot(index="SEQN", columns="hour", values="mean_mov").reindex(columns=range(24))

    # Sort rows by each person's peak-activity hour, so structure is visible.
    order = np.nan_to_num(mat.values).argmax(axis=1).argsort()
    mat = mat.iloc[order]

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(mat.values, aspect="auto", cmap="viridis", interpolation="nearest")
    fig.colorbar(im, ax=ax, label="Mean movement (MIMS)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel(f"{n_participants} participants (sorted by active-start time)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_yticks([])
    ax.set_title("Daily activity rhythms across participants (cleaned data)\n"
                 "Each row is one person. Dark bands are rest or masked minutes.")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig_population_heatmap.png", dpi=150)
    plt.close()
    print("Wrote fig_population_heatmap.png")

fig_population_heatmap(clean, OUT_DIR, n_participants=100)

# Spark work is done.
spark.stop()


# FIGURE 4 - Pipeline diagram (no data; pure matplotlib drawing)
INK, MUTED   = "#1f2933", "#5a6673"
INPUT_C      = "#e8eaed"
STAGE_C      = "#4c78a8"
OUT_C        = "#3a7d44"
VALID_C      = "#f2c14e"
WHITE        = "#ffffff"

fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13)
ax.set_ylim(0, 6.2)
ax.axis("off")

def box(x, y, w, h, color, radius=0.12, lw=0, edge="none"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        linewidth=lw, edgecolor=edge, facecolor=color, zorder=2))

def arrow(x1, y1, x2, y2, color=MUTED):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=18, linewidth=2, color=color, zorder=3))

ax.text(6.5, 5.85, "Data Pipeline: Raw Sensor Files to Analysis-Ready Dataset",
        ha="center", va="top", fontsize=16, fontweight="bold", color=INK)
ax.text(6.5, 5.42, "NHANES 2011 to 2014 wrist accelerometry  ·  3,000-participant development sample",
        ha="center", va="top", fontsize=10.5, color=MUTED)

y, h = 3.2, 1.5
cy = y + h/2

box(0.3, y, 2.1, h, INPUT_C)
ax.text(1.35, cy+0.33, "Raw CSVs", ha="center", va="center",
        fontsize=12, fontweight="bold", color=INK)
ax.text(1.35, cy-0.12, "3 grids:\nmovement, wear-state,\nquality-flags",
        ha="center", va="center", fontsize=8.6, color=MUTED, linespacing=1.3)

stages = [
    (3.0, "1. Ingest",  "01_csv_to_parquet.py", "CSV to Parquet\nexplicit schema\nper grid"),
    (6.0, "2. Cleanse", "04_cleanse.py",        "reshape wide to long\nmask bad minutes\ndrop weak days"),
    (9.0, "3. Curate",  "06_curate.py",         "attach cycle +\ndemographics\npartition by cycle"),
]
bw = 2.4
for x, title, script, body in stages:
    box(x, y, bw, h, STAGE_C)
    ax.text(x+bw/2, cy+0.45, title, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=WHITE)
    ax.text(x+bw/2, cy-0.12, body, ha="center", va="center",
            fontsize=9, color=WHITE, linespacing=1.35)
    ax.text(x+bw/2, y-0.28, script, ha="center", va="center",
            fontsize=8, style="italic", color=MUTED, family="monospace")

box(11.8, y, 0.95, h, OUT_C)
ax.text(12.27, cy, "Clean\ndataset", ha="center", va="center",
        fontsize=11, fontweight="bold", color=WHITE, linespacing=1.3)

arrow(2.45, cy, 2.95, cy)
arrow(5.45, cy, 5.95, cy)
arrow(8.45, cy, 8.95, cy)
arrow(11.45, cy, 11.75, cy)

ax.text(4.2, 2.35, "130,186 participant-days  ·  1,443 columns per grid",
        ha="center", va="center", fontsize=9, color=INK)
ax.text(7.2, 2.35, "31% of days dropped (under 10h valid wear)",
        ha="center", va="center", fontsize=9, color=INK)
ax.text(10.2, 2.35, "partitioned into 2 NHANES cycles",
        ha="center", va="center", fontsize=9, color=INK)

box(3.0, 0.55, 8.4, 0.72, VALID_C, radius=0.1)
ax.text(3.25, 0.91, "Validation at each stage",
        ha="left", va="center", fontsize=10, fontweight="bold", color=INK)
ax.text(7.9, 0.91,
        "value inspection + masking checks  ·  caught 2 silent data bugs before they propagated",
        ha="center", va="center", fontsize=8.8, color=INK)

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/fig_pipeline.png", dpi=150, bbox_inches="tight")
plt.close()
print("Wrote fig_pipeline.png")