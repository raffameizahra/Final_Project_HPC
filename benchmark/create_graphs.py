
import os
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================

SUMMARY_FILE = "benchmark/benchmark_interleaved_summary.csv"
RAW_FILE = "benchmark/benchmark_interleaved_raw.csv"

OUTPUT_DIR = "report/graphs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# LOAD DATA
# ==========================================

summary = pd.read_csv(SUMMARY_FILE)
raw = pd.read_csv(RAW_FILE)

# Sequential baseline
sequential_time = summary.loc[
    summary["mode"] == "Sequential",
    "mean_ms"
].iloc[0]

# OpenMP configurations
openmp = summary[summary["mode"] == "OpenMP"].copy()
openmp = openmp.sort_values("threads")

openmp["speedup"] = (
    sequential_time / openmp["mean_ms"]
)

openmp["efficiency"] = (
    openmp["speedup"] / openmp["threads"] * 100
)

# ==========================================
# GRAPH 1: EXECUTION TIME
# ==========================================

labels = ["Sequential"] + [
    f"OpenMP {t}" for t in openmp["threads"]
]

times = [sequential_time] + list(openmp["mean_ms"])

plt.figure(figsize=(9, 5))
plt.bar(labels, times)
plt.title("Execution Time Comparison")
plt.xlabel("Configuration")
plt.ylabel("Mean Execution Time (ms)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/execution_time.png",
    dpi=300
)
plt.close()

# ==========================================
# GRAPH 2: SPEEDUP
# ==========================================

plt.figure(figsize=(9, 5))
plt.bar(
    [f"{t} Threads" for t in openmp["threads"]],
    openmp["speedup"]
)
plt.axhline(
    y=1.0,
    linestyle="--",
    label="Sequential baseline"
)
plt.title("OpenMP Speedup")
plt.xlabel("Number of Threads")
plt.ylabel("Speedup")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/speedup.png",
    dpi=300
)
plt.close()

# ==========================================
# GRAPH 3: PARALLEL EFFICIENCY
# ==========================================

plt.figure(figsize=(9, 5))
plt.bar(
    [f"{t} Threads" for t in openmp["threads"]],
    openmp["efficiency"]
)
plt.axhline(
    y=100,
    linestyle="--",
    label="100% efficiency"
)
plt.title("OpenMP Parallel Efficiency")
plt.xlabel("Number of Threads")
plt.ylabel("Efficiency (%)")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/parallel_efficiency.png",
    dpi=300
)
plt.close()

# ==========================================
# GRAPH 4: EXECUTION TIME DISTRIBUTION
# ==========================================

configurations = [
    ("Sequential", 1)
]

for threads in sorted(openmp["threads"]):
    configurations.append(("OpenMP", threads))

box_data = []

for mode, threads in configurations:

    values = raw.loc[
        (raw["mode"] == mode) &
        (raw["threads"] == threads),
        "time_ms"
    ].tolist()

    box_data.append(values)

box_labels = [
    "Sequential"
    if mode == "Sequential"
    else f"OpenMP {threads}"
    for mode, threads in configurations
]

plt.figure(figsize=(10, 5))
plt.boxplot(
    box_data,
    tick_labels=box_labels
)
plt.title("Execution Time Distribution")
plt.xlabel("Configuration")
plt.ylabel("Execution Time (ms)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/execution_time_boxplot.png",
    dpi=300
)
plt.close()

# ==========================================
# PRINT SUMMARY
# ==========================================

print("\n===== BENCHMARK ANALYSIS =====")
print(f"Sequential mean: {sequential_time:.4f} ms")

print("\nOpenMP performance:")
print(
    openmp[
        ["threads", "mean_ms", "speedup", "efficiency"]
    ].to_string(index=False)
)

print("\nGraphs successfully saved:")
for filename in [
    "execution_time.png",
    "speedup.png",
    "parallel_efficiency.png",
    "execution_time_boxplot.png"
]:
    print(f"{OUTPUT_DIR}/{filename}")
