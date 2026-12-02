
import csv
import os
import re
import random
import subprocess
import statistics
from pathlib import Path

# ==========================================
# PATH CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

SEQUENTIAL = ROOT / "src/cpp/kmeans/kmeans_sequential.exe"
OPENMP = ROOT / "src/cpp/kmeans/kmeans_openmp.exe"

OUTPUT_RAW = ROOT / "benchmark/benchmark_extended_raw.csv"
OUTPUT_SUMMARY = ROOT / "benchmark/benchmark_extended_summary.csv"

REPEATS = 10
THREADS = [1, 2, 4, 6, 8, 12]
RANDOM_SEED = 42


# ==========================================
# VALIDATION
# ==========================================

def validate_files():
    if not SEQUENTIAL.exists():
        raise FileNotFoundError(
            f"Sequential executable tidak ditemukan: {SEQUENTIAL}"
        )

    if not OPENMP.exists():
        raise FileNotFoundError(
            f"OpenMP executable tidak ditemukan: {OPENMP}"
        )

    OUTPUT_RAW.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# RUN PROGRAM
# ==========================================

def run_program(command, env=None):
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True
    )

    match = re.search(
        r"Execution time\s*:\s*([0-9.]+)\s*ms",
        result.stdout
    )

    if not match:
        raise RuntimeError(
            "Execution time tidak ditemukan:\n"
            + result.stdout
        )

    return float(match.group(1))


# ==========================================
# CONFIGURATION TASKS
# ==========================================

def create_tasks():
    tasks = [
        {
            "mode": "Sequential",
            "threads": 1
        }
    ]

    for thread in THREADS:
        tasks.append({
            "mode": "OpenMP",
            "threads": thread
        })

    return tasks


def execute_task(task):
    if task["mode"] == "Sequential":
        command = [str(SEQUENTIAL)]
        env = os.environ.copy()

    else:
        command = [str(OPENMP)]
        env = {
            **os.environ,
            "OMP_NUM_THREADS": str(task["threads"])
        }

    return run_program(command, env)


# ==========================================
# WARM-UP
# ==========================================

def warm_up(tasks):
    print("\nWarm-up seluruh konfigurasi...")

    for task in tasks:
        execute_task(task)

        print(
            f"Warm-up selesai: {task['mode']} "
            f"- {task['threads']} thread(s)"
        )


# ==========================================
# INTERLEAVED BENCHMARK
# ==========================================

def run_benchmark(tasks):

    records = []

    rng = random.Random(RANDOM_SEED)

    print("\n==========================================")
    print(" INTERLEAVED BENCHMARK")
    print("==========================================")

    for repeat in range(1, REPEATS + 1):

        # Acak urutan konfigurasi pada setiap putaran.
        round_tasks = tasks.copy()
        rng.shuffle(round_tasks)

        print(
            f"\n===== ROUND {repeat}/{REPEATS} ====="
        )

        for task in round_tasks:

            elapsed = execute_task(task)

            records.append({
                "mode": task["mode"],
                "threads": task["threads"],
                "repeat": repeat,
                "time_ms": elapsed
            })

            print(
                f"{task['mode']:10} | "
                f"Threads: {task['threads']} | "
                f"Time: {elapsed:.4f} ms"
            )

    return records


# ==========================================
# SAVE RAW RESULTS
# ==========================================

def save_raw_results(records):

    with open(
        OUTPUT_RAW,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fields = [
            "mode",
            "threads",
            "repeat",
            "time_ms"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)


# ==========================================
# CALCULATE SUMMARY
# ==========================================

def calculate_summary(records):

    groups = {}

    for row in records:

        key = (
            row["mode"],
            row["threads"]
        )

        groups.setdefault(key, []).append(
            row["time_ms"]
        )

    summary = []

    for (mode, thread), times in groups.items():

        summary.append({
            "mode": mode,
            "threads": thread,
            "runs": len(times),
            "mean_ms": statistics.mean(times),
            "median_ms": statistics.median(times),
            "min_ms": min(times),
            "max_ms": max(times)
        })

    return summary


def save_summary(summary):

    with open(
        OUTPUT_SUMMARY,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fields = [
            "mode",
            "threads",
            "runs",
            "mean_ms",
            "median_ms",
            "min_ms",
            "max_ms"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(summary)


# ==========================================
# DISPLAY SUMMARY
# ==========================================

def display_summary(summary):

    print("\n==========================================")
    print(" INTERLEAVED BENCHMARK SUMMARY")
    print("==========================================")

    for row in summary:

        print(
            f"{row['mode']:10} | "
            f"Threads: {row['threads']} | "
            f"Mean: {row['mean_ms']:.4f} ms | "
            f"Median: {row['median_ms']:.4f} ms | "
            f"Min: {row['min_ms']:.4f} ms | "
            f"Max: {row['max_ms']:.4f} ms"
        )


# ==========================================
# MAIN
# ==========================================

def main():

    validate_files()

    tasks = create_tasks()

    print("==========================================")
    print(" K-MEANS INTERLEAVED BENCHMARK")
    print("==========================================")

    print("Dataset: customer_rfm_scaled.csv")
    print("Repeats per configuration:", REPEATS)
    print("Configurations:", len(tasks))
    print("Total measurements:", REPEATS * len(tasks))
    print("Random seed:", RANDOM_SEED)

    warm_up(tasks)

    records = run_benchmark(tasks)

    save_raw_results(records)

    summary = calculate_summary(records)

    save_summary(summary)

    display_summary(summary)

    print("\nTotal measurements:", len(records))
    print("Raw results:", OUTPUT_RAW)
    print("Summary results:", OUTPUT_SUMMARY)

    print("\nInterleaved benchmark selesai.")


if __name__ == "__main__":

    try:
        main()

    except subprocess.CalledProcessError as error:
        print("\nERROR: Program benchmark gagal.")
        print(error.stderr)

    except Exception as error:
        print("\nERROR:", error)

