
from pathlib import Path
import os
import re
import subprocess

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
KMEANS = ROOT / "src" / "cpp" / "kmeans"
BENCHMARK = ROOT / "benchmark" / "synthetic_benchmark_k5_summary.csv"

SEQUENTIAL = KMEANS / "kmeans_sequential_k5.exe"
OPENMP = KMEANS / "kmeans_openmp_k5.exe"

DLL_PATH = r"C:\msys64\ucrt64\bin"

DATASETS = {
    "10.000 pelanggan": ROOT / "dataset/synthetic/customer_rfm_10000.csv",
    "100.000 pelanggan": ROOT / "dataset/synthetic/customer_rfm_100000.csv",
    "500.000 pelanggan": ROOT / "dataset/synthetic/customer_rfm_500000.csv",
    "1.000.000 pelanggan": ROOT / "dataset/synthetic/customer_rfm_1000000.csv",
    "Retail RFM": ROOT / "dataset/processed/customer_rfm_scaled.csv",
}


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Segmentation | HPC",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# CUSTOM UI / UX
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif !important;
}

.stApp {
    background-color: #F7F4F0;
    color: #342B2C;
}

.block-container {
    max-width: 1450px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #342B2C !important;
    font-family: 'Poppins', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: -0.5px;
}

h1 {
    font-size: 2.1rem !important;
}

h2 {
    font-size: 1.55rem !important;
}

p, label, span {
    font-family: 'Poppins', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #F0EBE6;
    border-right: 1px solid #E5DCD7;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #65283B !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 28px;
    border-bottom: 1px solid #E5DCD7;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #77696A;
    font-family: 'Poppins', sans-serif;
    font-weight: 500;
    padding: 13px 4px;
}

.stTabs [aria-selected="true"] {
    color: #65283B !important;
    border-bottom: 3px solid #65283B !important;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #65283B !important;
    color: #FFFFFF !important;
    border: 1px solid #65283B !important;
    border-radius: 9px !important;
    font-family: 'Poppins', sans-serif !important;
    font-weight: 500 !important;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #7D3A50 !important;
    border-color: #7D3A50 !important;
}

.stSelectbox div[data-baseweb="select"],
.stTextInput input,
.stNumberInput input {
    border-radius: 9px !important;
    border-color: #DED3D0 !important;
    font-family: 'Poppins', sans-serif !important;
}

.stRadio [role="radiogroup"] {
    gap: 12px;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #EAE2DE;
    border-radius: 12px;
    padding: 18px 20px;
}

[data-testid="stMetricLabel"] {
    color: #817276 !important;
    font-size: 0.82rem !important;
}

[data-testid="stMetricValue"] {
    color: #65283B !important;
    font-weight: 600 !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E8DFDA;
    border-radius: 10px;
    overflow: hidden;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #B88A98;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #E5DCD7 !important;
}

.stCaption {
    color: #8A7A7D !important;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================

st.title("Customer Segmentation")
st.caption(
    "CUSTOMER ANALYTICS  /  K-MEANS  /  HIGH PERFORMANCE COMPUTING"
)
st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("Configuration")
st.sidebar.caption("CUSTOMER SEGMENTATION SYSTEM")

dataset_name = st.sidebar.selectbox(
    "Select Dataset",
    list(DATASETS.keys())
)

uploaded = st.sidebar.file_uploader(
    "Upload Custom CSV",
    type=["csv"]
)

st.sidebar.divider()

method = st.sidebar.radio(
    "Algorithm",
    ["Sequential", "OpenMP"]
)

threads = 1

if method == "OpenMP":
    threads = st.sidebar.select_slider(
        "Number of Threads",
        options=[1, 2, 4, 8],
        value=8
    )

st.sidebar.divider()

st.sidebar.info("Clustering configuration: K = 5")


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    if uploaded is not None:
        df = pd.read_csv(uploaded)
    else:
        df = pd.read_csv(DATASETS[dataset_name])

    required = [
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary"
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required].copy()

    for column in ["Recency", "Frequency", "Monetary"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=["Recency", "Frequency", "Monetary"]
    ).reset_index(drop=True)

    if len(df) < 5:
        raise ValueError(
            "At least 5 valid records are required."
        )

    return df


# ============================================================
# RUN K-MEANS
# ============================================================

def run_kmeans(df):

    RESULTS.mkdir(parents=True, exist_ok=True)

    input_file = RESULTS / "streamlit_input.csv"
    df.to_csv(input_file, index=False)

    if method == "Sequential":
        exe = SEQUENTIAL
        output_file = RESULTS / "sequential_clusters.csv"
    else:
        exe = OPENMP
        output_file = RESULTS / "openmp_clusters.csv"

    if not exe.exists():
        raise FileNotFoundError(
            f"Executable not found: {exe}"
        )

    if output_file.exists():
        output_file.unlink()

    env = os.environ.copy()
    env["PATH"] = (
        DLL_PATH + os.pathsep + env.get("PATH", "")
    )

    if method == "OpenMP":
        env["OMP_NUM_THREADS"] = str(threads)

    process = subprocess.run(
        [
            str(exe),
            str(input_file.resolve())
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600
    )

    console = process.stdout + "\n" + process.stderr

    if process.returncode != 0:
        raise RuntimeError(
            f"C++ execution failed: {process.returncode}\n{console}"
        )

    if not output_file.exists():
        raise RuntimeError(
            "Clustering output file not found.\n" + console
        )

    assignments = pd.read_csv(output_file)

    if len(assignments) != len(df):
        raise RuntimeError(
            "Cluster assignment count does not match dataset."
        )

    result = df.copy()
    result["Cluster"] = assignments["Cluster"].astype(int)

    def get_value(pattern, cast=str):
        match = re.search(
            pattern,
            console,
            re.IGNORECASE
        )
        return cast(match.group(1)) if match else None

    metrics = {
        "customers": get_value(
            r"Customers\s*:\s*(\d+)", int
        ),
        "clusters": get_value(
            r"Clusters\s*:\s*(\d+)", int
        ),
        "iterations": get_value(
            r"Iterations\s*:\s*(\d+)", int
        ),
        "time": get_value(
            r"Execution time\s*:\s*([0-9.eE+-]+)\s*ms",
            float
        ),
        "converged": get_value(
            r"Converged\s*:\s*(Yes|No)"
        )
    }

    centroid_pattern = (
        r"Cluster\s+(\d+):\s*"
        r"([-+0-9.eE]+)\s+"
        r"([-+0-9.eE]+)\s+"
        r"([-+0-9.eE]+)"
        r"\s*\|\s*Customers:\s*(\d+)"
    )

    centroids = []

    for match in re.finditer(centroid_pattern, console):
        centroids.append({
            "Cluster": int(match.group(1)),
            "Recency": float(match.group(2)),
            "Frequency": float(match.group(3)),
            "Monetary": float(match.group(4)),
            "Jumlah pelanggan": int(match.group(5))
        })

    if metrics["time"] is None:
        raise RuntimeError(
            "Execution time could not be parsed.\n" + console
        )

    if not centroids:
        raise RuntimeError(
            "Centroid data could not be parsed.\n" + console
        )

    return (
        result,
        metrics,
        pd.DataFrame(centroids),
        console
    )


# ============================================================
# NAVIGATION TABS
# ============================================================

tab1, tab2, tab3 = st.tabs([
    "Clustering",
    "Benchmark",
    "About"
])


# ============================================================
# TAB 1 - CLUSTERING
# ============================================================

with tab1:

    st.header("Dataset Overview")

    try:
        df = load_dataset()

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Customers", f"{len(df):,}")
        c2.metric("RFM Features", "3")
        c3.metric("Clusters", "5")

        st.dataframe(
            df.head(10),
            width="stretch"
        )

        st.divider()
        st.subheader("Clustering Configuration")

        st.write(f"Algorithm: **{method}**")
        st.write(f"Threads: **{threads}**")
        st.write("Clusters: **5**")

        if st.button("Run Clustering", type="primary"):

            with st.spinner("Processing K-Means..."):

                result, metrics, centroids, console = run_kmeans(df)

                st.session_state["result"] = result
                st.session_state["metrics"] = metrics
                st.session_state["centroids"] = centroids
                st.session_state["console"] = console
                st.session_state["method"] = method
                st.session_state["threads"] = threads
                st.session_state["dataset_size"] = len(df)

                st.success("Clustering completed successfully.")

    except subprocess.TimeoutExpired:
        st.error(
            "Clustering exceeded the 600-second time limit."
        )

    except Exception as e:
        st.error(str(e))

    if "result" in st.session_state:

        result = st.session_state["result"]
        metrics = st.session_state["metrics"]

        st.divider()
        st.header("Clustering Results")

        a, b, c, d = st.columns(4)

        a.metric("Customers", f"{metrics['customers']:,}")
        b.metric("Clusters", metrics["clusters"])
        c.metric("Iterations", metrics["iterations"])
        d.metric("Execution Time", f"{metrics['time']:.3f} ms")

        st.caption(
            f"Method: {st.session_state['method']} | "
            f"Threads: {st.session_state['threads']} | "
            f"Converged: {metrics['converged']}"
        )

        counts = (
            result["Cluster"]
            .value_counts()
            .sort_index()
            .rename_axis("Cluster")
            .reset_index(name="Customers")
        )

        left, right = st.columns(2)

        with left:
            st.plotly_chart(
                px.bar(
                    counts,
                    x="Cluster",
                    y="Customers",
                    color="Cluster",
                    title="Customers per Cluster"
                ),
                width="stretch"
            )

        with right:
            st.plotly_chart(
                px.pie(
                    counts,
                    names="Cluster",
                    values="Customers",
                    hole=0.4,
                    title="Cluster Distribution"
                ),
                width="stretch"
            )

        st.subheader("RFM Cluster Visualization")

        plot_data = result

        if len(result) > 20000:
            plot_data = result.sample(
                20000,
                random_state=42
            )

        st.plotly_chart(
            px.scatter_3d(
                plot_data,
                x="Recency",
                y="Frequency",
                z="Monetary",
                color=plot_data["Cluster"].astype(str),
                title="Customer Segmentation"
            ),
            width="stretch"
        )

        st.subheader("Cluster Centroids")

        st.dataframe(
            st.session_state["centroids"],
            width="stretch"
        )

        st.download_button(
            "Download Cluster Results",
            result.to_csv(index=False).encode("utf-8"),
            file_name="customer_clusters_k5.csv",
            mime="text/csv",
            width="stretch"
        )

        with st.expander("C++ Execution Log"):
            st.code(st.session_state["console"])



# ============================================================
# TAB 2 - BENCHMARK
# ============================================================

with tab2:

    st.header("Performance Analysis")

    if BENCHMARK.exists():

        bench = pd.read_csv(BENCHMARK)

        required_columns = [
            "N", "mode", "threads", "runs",
            "mean_ms", "median_ms", "stddev_ms",
            "speedup", "efficiency_percent",
            "overhead_ms", "mean_iterations"
        ]

        missing = [
            col for col in required_columns
            if col not in bench.columns
        ]

        if missing:
            st.error(f"Benchmark columns missing: {missing}")

        else:

            # Normalize data types
            bench["N"] = pd.to_numeric(bench["N"])
            bench["threads"] = pd.to_numeric(bench["threads"])
            bench["mean_ms"] = pd.to_numeric(bench["mean_ms"])
            bench["speedup"] = pd.to_numeric(bench["speedup"])
            bench["efficiency_percent"] = pd.to_numeric(
                bench["efficiency_percent"]
            )

            bench["mode"] = bench["mode"].astype(str).str.strip()

            st.caption(
                "Select a dataset size and thread configuration "
                "to explore benchmark performance."
            )

            # ------------------------------------------------
            # BENCHMARK FILTER
            # ------------------------------------------------

            dataset_options = sorted(
                bench["N"].dropna().unique().tolist()
            )

            thread_options = sorted(
                bench.loc[
                    bench["mode"] == "OpenMP", "threads"
                ].dropna().unique().tolist()
            )

            col1, col2 = st.columns(2)

            with col1:
                default_n = (
                    dataset_options.index(1000000)
                    if 1000000 in dataset_options
                    else len(dataset_options) - 1
                )

                selected_n = st.selectbox(
                    "Dataset Size",
                    dataset_options,
                    index=default_n,
                    format_func=lambda x: f"{int(x):,} customers",
                    key="benchmark_dataset_filter"
                )

            with col2:
                default_thread = (
                    thread_options.index(8)
                    if 8 in thread_options
                    else len(thread_options) - 1
                )

                selected_threads = st.selectbox(
                    "OpenMP Threads",
                    thread_options,
                    index=default_thread,
                    format_func=lambda x: f"{int(x)} Threads",
                    key="benchmark_thread_filter"
                )

            # Filter selected dataset
            selected_data = bench[
                bench["N"] == selected_n
            ].copy()

            # Sequential baseline
            seq = selected_data[
                selected_data["mode"] == "Sequential"
            ]

            # Selected OpenMP configuration
            omp = selected_data[
                (selected_data["mode"] == "OpenMP")
                & (selected_data["threads"] == selected_threads)
            ]

            st.divider()

            # ------------------------------------------------
            # KPI
            # ------------------------------------------------

            st.subheader(
                f"Performance Results - {int(selected_n):,} Customers"
            )

            if not seq.empty and not omp.empty:

                sequential_time = seq.iloc[0]["mean_ms"]
                openmp_time = omp.iloc[0]["mean_ms"]

                speedup_value = (
                    sequential_time / openmp_time
                    if openmp_time > 0 else 0
                )

                reduction = (
                    (sequential_time - openmp_time)
                    / sequential_time * 100
                    if sequential_time > 0 else 0
                )

                a, b, c = st.columns(3)

                a.metric(
                    "Speedup",
                    f"{speedup_value:.2f}×"
                )

                b.metric(
                    f"OpenMP Time ({selected_threads} Threads)",
                    f"{openmp_time:.2f} ms"
                )

                c.metric(
                    "Time Reduction",
                    f"{reduction:.2f}%"
                )

                st.caption(
                    f"Sequential: {sequential_time:.2f} ms | "
                    f"OpenMP ({selected_threads} threads): "
                    f"{openmp_time:.2f} ms"
                )

            else:
                st.warning(
                    "Sequential or selected OpenMP benchmark "
                    "data is unavailable for this dataset size."
                )

            st.divider()

            # ------------------------------------------------
            # EXECUTION TIME
            # ------------------------------------------------

            st.subheader("Execution Time Comparison")

            st.plotly_chart(
                px.bar(
                    selected_data,
                    x="mode",
                    y="mean_ms",
                    color="threads",
                    barmode="group",
                    title=(
                        f"Execution Time - "
                        f"{int(selected_n):,} Customers"
                    ),
                    labels={
                        "mode": "Algorithm",
                        "mean_ms": "Execution Time (ms)",
                        "threads": "Threads"
                    }
                ),
                width="stretch"
            )

            # ------------------------------------------------
            # SPEEDUP AND EFFICIENCY
            # ------------------------------------------------

            omp_selected = selected_data[
                selected_data["mode"] == "OpenMP"
            ].sort_values("threads")

            left, right = st.columns(2)

            with left:

                st.plotly_chart(
                    px.line(
                        omp_selected,
                        x="threads",
                        y="speedup",
                        markers=True,
                        title="Speedup by Thread Count",
                        labels={
                            "threads": "Number of Threads",
                            "speedup": "Speedup"
                        }
                    ),
                    width="stretch"
                )

            with right:

                st.plotly_chart(
                    px.line(
                        omp_selected,
                        x="threads",
                        y="efficiency_percent",
                        markers=True,
                        title="Parallel Efficiency",
                        labels={
                            "threads": "Number of Threads",
                            "efficiency_percent": "Efficiency (%)"
                        }
                    ),
                    width="stretch"
                )

            st.divider()

            # ------------------------------------------------
            # BENCHMARK DATA
            # ------------------------------------------------

            with st.expander("Benchmark Data", expanded=False):

                st.markdown("### Detailed Benchmark Results")

                filter1, filter2 = st.columns(2)

                with filter1:
                    selected_mode = st.selectbox(
                        "Algorithm",
                        ["All"] + sorted(
                            selected_data["mode"].unique().tolist()
                        ),
                        key="benchmark_table_mode"
                    )

                with filter2:
                    selected_table_threads = st.selectbox(
                        "Thread Configuration",
                        ["All"] + sorted(
                            selected_data["threads"].unique().tolist()
                        ),
                        key="benchmark_table_threads"
                    )

                filtered = selected_data.copy()

                if selected_mode != "All":
                    filtered = filtered[
                        filtered["mode"] == selected_mode
                    ]

                if selected_table_threads != "All":
                    filtered = filtered[
                        filtered["threads"] == selected_table_threads
                    ]

                st.caption(
                    f"Showing {len(filtered)} benchmark configurations "
                    f"for {int(selected_n):,} customers."
                )

                st.dataframe(
                    filtered,
                    width="stretch",
                    height=400
                )

                st.download_button(
                    "Download Benchmark CSV",
                    filtered.to_csv(index=False).encode("utf-8"),
                    file_name="filtered_benchmark.csv",
                    mime="text/csv",
                    width="stretch"
                )

    else:
        st.error("K=5 benchmark file not found.")



# ============================================================
# TAB 3 - ABOUT
# ============================================================

with tab3:

    st.header("Project Information")

    st.write(
        "Customer segmentation application using the K-Means "
        "algorithm with Sequential and OpenMP implementations."
    )

    st.markdown("""
    **Project Specifications**

    - Algorithm: K-Means
    - Number of Clusters: K = 5
    - Features: Recency, Frequency, Monetary
    - Parallelization: OpenMP
    - Thread Options: 1, 2, 4, 8
    - Benchmark: Final K=5 experiment
    """)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "CUSTOMER SEGMENTATION  /  K-MEANS  /  HPC PROJECT"
)
