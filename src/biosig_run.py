"""Shared run configuration for the pipeline stages (04-14).

BIOSIG_RUN selects the input grids and the output-directory suffix:
  sample (default)  3,000-participant grids, original paths, original Spark settings
  full              full-population grids, every output path gets the _full suffix
  check             sample grids with the full-run code paths and a _check suffix,
                    used to test the parameterized pipeline against the sample outputs

With BIOSIG_RUN unset, every path and Spark setting is identical to the original scripts.

Also usable as a CLI from run_full_pipeline.sh:
  python biosig_run.py exec STAGE -- CMD...   run a stage, report time and peak memory
  python biosig_run.py prune DIR...           delete finished intermediates (suffixed runs only)
  python biosig_run.py note KEY=VALUE...      add run-level metadata to pipeline_stats.json
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

RUN = os.environ.get("BIOSIG_RUN", "sample")
if RUN not in ("sample", "full", "check"):
    raise ValueError(f"BIOSIG_RUN must be sample, full or check, not {RUN!r}")

BASE = "/home/coder/biosig-priv/data"
DATA_DIR = f"file://{BASE}"
if RUN == "full":
    GRIDS_DIR = f"file://{BASE}/parquet"          # full-population grids
    SFX = "_full"
else:
    GRIDS_DIR = f"file://{BASE}/parquet_sample"    # 3,000-participant sample
    SFX = "_check" if RUN == "check" else ""

IS_FULL = RUN == "full"
FRESH = os.environ.get("BIOSIG_FRESH", "0") == "1" or "--fresh" in sys.argv
RESULTS_DIR = Path(f"{BASE}/results{SFX}")
SPARK_TMP = "/home/coder/biosig-priv/spark-tmp" + (f"/{RUN}" if SFX else "")
STAGE = Path(sys.argv[0]).stem
_STARTED = time.time()


def out(name):
    """URI of a run-specific data directory, e.g. out('parquet_clean')."""
    return f"{DATA_DIR}/{name}{SFX}"


def local(uri):
    return Path(uri.removeprefix("file://"))


def pick(sample, full):
    """Value for this run: sample/check keep the original setting, full uses the scaled one."""
    return full if IS_FULL else sample


def spark_session(app, memory, partitions=None, extra=None):
    """Build the local SparkSession.

    memory and partitions are (sample, full) pairs; None means "leave Spark's default",
    which is what the original scripts did. BIOSIG_DRIVER_MEM / BIOSIG_SHUFFLE_PARTITIONS
    override the full-run values only.
    """
    from pyspark.sql import SparkSession

    driver_memory = pick(*memory)
    shuffle_partitions = pick(*partitions) if partitions else None
    if IS_FULL:
        driver_memory = os.environ.get("BIOSIG_DRIVER_MEM", driver_memory)
        shuffle_partitions = os.environ.get("BIOSIG_SHUFFLE_PARTITIONS", shuffle_partitions)

    builder = (SparkSession.builder
        .appName(app)
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.local.dir", SPARK_TMP))
    if shuffle_partitions is not None:
        builder = builder.config("spark.sql.shuffle.partitions", str(shuffle_partitions))
    if SFX:
        Path(SPARK_TMP).mkdir(parents=True, exist_ok=True)
        # Long stages (12_controls) otherwise keep dead shuffle files for up to 30 min.
        builder = builder.config("spark.cleaner.periodicGC.interval", "5min")
        # The console progress bar floods a nohup log with carriage-return redraws.
        builder = builder.config("spark.ui.showConsoleProgress", "false")
    for key, value in (extra or {}).items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    print(f"[biosig] run={RUN} stage={STAGE} driver.memory={driver_memory} "
          f"shuffle.partitions={spark.conf.get('spark.sql.shuffle.partitions')}", flush=True)
    return spark


def _delete(path):
    path = Path(path)
    if not SFX or not path.name.endswith(SFX):
        raise RuntimeError(f"Refusing to delete {path}: only {SFX or 'suffixed'} run outputs may be removed.")
    if path.exists():
        shutil.rmtree(path)
        print(f"[biosig] deleted {path}", flush=True)


def fresh(*uris):
    """With --fresh / BIOSIG_FRESH=1, delete this stage's outputs before writing.

    Never touches the sample run's directories (they have no suffix).
    """
    if not FRESH:
        return
    if not SFX:
        print("[biosig] --fresh ignored for the sample run; its outputs are never deleted.", flush=True)
        return
    for uri in uris:
        _delete(local(uri))


# ---------- report-ready exports in data/results{SFX}/ ----------

def _atomic_write(path, text):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def export_csv(df, name):
    """Write a Spark DataFrame as ONE named CSV file in the results folder.

    Spark writes a single part file via coalesce(1); it is then renamed, so this
    never collects the data on the driver and works for any size.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    target = RESULTS_DIR / f"{name}.csv"
    staging = RESULTS_DIR / f".{name}_staging"
    if staging.exists():
        shutil.rmtree(staging)
    df.coalesce(1).write.option("header", True).csv(staging.as_uri())
    parts = list(staging.glob("part-*.csv"))
    if len(parts) != 1:
        raise RuntimeError(f"Expected one CSV part file for {name}, found {len(parts)}")
    os.replace(parts[0], target)
    shutil.rmtree(staging)
    print(f"[biosig] exported {target}", flush=True)


def export_json(obj, name):
    target = RESULTS_DIR / f"{name}.json"
    _atomic_write(target, json.dumps(obj, indent=2, default=str) + "\n")
    print(f"[biosig] exported {target}", flush=True)


def _update_stats(update):
    path = RESULTS_DIR / "pipeline_stats.json"
    stats = json.loads(path.read_text()) if path.exists() else {"run": RUN, "stages": {}}
    update(stats)
    _atomic_write(path, json.dumps(stats, indent=2, default=str) + "\n")


def record(**values):
    """Merge this stage's counts into pipeline_stats.json, with its wall-clock seconds."""
    def update(stats):
        entry = stats["stages"].setdefault(STAGE, {})
        entry.update(values)
        entry["python_seconds"] = round(time.time() - _STARTED, 1)
        entry["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _update_stats(update)


# ---------- CLI helpers for the orchestrator ----------

def _tree_rss_bytes(root_pid):
    """Resident memory of a process and all its descendants (reads /proc only)."""
    children = {}
    rss = {}
    page = os.sysconf("SC_PAGE_SIZE")
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            with open(f"/proc/{entry}/statm") as f:
                rss[int(entry)] = int(f.read().split()[1]) * page
            children.setdefault(int(fields[1]), []).append(int(entry))
        except (OSError, IndexError, ValueError):
            continue
    total, stack = 0, [root_pid]
    while stack:
        pid = stack.pop()
        total += rss.get(pid, 0)
        stack.extend(children.get(pid, []))
    return total


def _cgroup_bytes():
    try:
        return int(Path("/sys/fs/cgroup/memory.current").read_text())
    except (OSError, ValueError):
        return 0


def _exec(stage, command):
    import subprocess
    gib = 1024 ** 3
    start = time.time()
    child = subprocess.Popen(command)
    peak_tree = peak_cgroup = 0
    while child.poll() is None:
        peak_tree = max(peak_tree, _tree_rss_bytes(child.pid))
        peak_cgroup = max(peak_cgroup, _cgroup_bytes())
        time.sleep(2)
    seconds = time.time() - start
    disk = shutil.disk_usage("/home/coder")
    # Peak container memory includes reclaimable page cache; the process-tree RSS
    # (Python driver + Spark JVM) is the stage's own footprint.
    summary = {
        "exit_code": child.returncode,
        "wall_seconds": round(seconds, 1),
        "peak_process_tree_rss_gib": round(peak_tree / gib, 2),
        "peak_container_memory_gib": round(peak_cgroup / gib, 2),
        "disk_free_gib_after": round(disk.free / gib, 1),
    }
    print(f"[biosig] {stage} " + " ".join(f"{k}={v}" for k, v in summary.items()), flush=True)

    def update(stats):
        stats["stages"].setdefault(stage, {}).update(summary)
    _update_stats(update)
    return child.returncode


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "exec":
        stage, separator, *child_command = sys.argv[2:]
        if separator != "--" or not child_command:
            raise SystemExit("usage: biosig_run.py exec STAGE -- CMD...")
        sys.exit(_exec(stage, child_command))
    elif command == "prune":
        for name in sys.argv[2:]:
            _delete(local(out(name)))
    elif command == "note":
        pairs = dict(arg.split("=", 1) for arg in sys.argv[2:])
        _update_stats(lambda stats: stats.setdefault("orchestrator", {}).update(pairs))
    else:
        raise SystemExit(__doc__)
