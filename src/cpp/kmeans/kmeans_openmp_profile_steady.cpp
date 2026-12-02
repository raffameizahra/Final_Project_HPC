
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <omp.h>

using namespace std;

// =====================================================
// K-MEANS CONFIGURATION
// =====================================================

const int K = 4;
const int FEATURES = 3;
const int MAX_ITERATIONS = 300;
const double TOLERANCE = 0.0001;
const unsigned int RANDOM_SEED = 42;

using Point = vector<double>;
using Dataset = vector<Point>;

using Clock = chrono::steady_clock;


// =====================================================
// LOAD DATASET FROM CSV
// =====================================================

Dataset loadCSV(const string& filename) {

    Dataset data;
    ifstream file(filename);

    if (!file.is_open()) {
        cerr << "ERROR: Cannot open input file: "
             << filename << endl;
        return data;
    }

    string line;
    getline(file, line);

    int lineNumber = 1;

    while (getline(file, line)) {

        lineNumber++;

        if (line.empty()) {
            continue;
        }

        stringstream ss(line);
        string value;
        Point point;

        try {

            // Skip CustomerID
            if (!getline(ss, value, ',')) {
                continue;
            }

            // Read Recency, Frequency, Monetary
            for (int j = 0; j < FEATURES; j++) {

                if (!getline(ss, value, ',')) {
                    point.clear();
                    break;
                }

                point.push_back(stod(value));
            }

            if (point.size() == FEATURES) {
                data.push_back(point);
            }
            else {
                cerr << "WARNING: Invalid CSV row "
                     << lineNumber << endl;
            }

        }
        catch (const exception& e) {

            cerr << "WARNING: Invalid data at row "
                 << lineNumber << ": "
                 << e.what() << endl;
        }
    }

    file.close();

    return data;
}


// =====================================================
// EUCLIDEAN DISTANCE
// =====================================================

double euclideanDistance(
    const Point& a,
    const Point& b
) {

    double sum = 0.0;

    for (int j = 0; j < FEATURES; j++) {

        double diff = a[j] - b[j];
        sum += diff * diff;
    }

    return sqrt(sum);
}


// =====================================================
// INITIALIZE CENTROIDS
// =====================================================

Dataset initializeCentroids(const Dataset& data) {

    Dataset centroids;

    mt19937 generator(RANDOM_SEED);

    vector<int> indices(data.size());

    for (int i = 0;
         i < static_cast<int>(data.size()); i++) {

        indices[i] = i;
    }

    shuffle(
        indices.begin(),
        indices.end(),
        generator
    );

    for (int c = 0; c < K; c++) {

        centroids.push_back(data[indices[c]]);
    }

    return centroids;
}


// =====================================================
// MAIN PROGRAM
// =====================================================

int main(int argc, char* argv[]) {

    string inputFile =
        "dataset/processed/customer_rfm_scaled.csv";

    if (argc >= 2) {
        inputFile = argv[1];
    }


    // -------------------------------------------------
    // STEP 1: LOAD DATASET
    // -------------------------------------------------

    Dataset data = loadCSV(inputFile);

    if (data.empty()) {

        cerr << "ERROR: Dataset is empty or invalid."
             << endl;

        return 1;
    }

    if (data.size() < K) {

        cerr << "ERROR: Dataset has fewer rows than K."
             << endl;

        return 1;
    }

    cout << "Dataset loaded: "
         << data.size()
         << " customers" << endl;


    // -------------------------------------------------
    // STEP 2: INITIALIZE K-MEANS
    // -------------------------------------------------

    Dataset centroids = initializeCentroids(data);

    vector<int> labels(data.size(), -1);

    int iterations = 0;
    bool converged = false;

    vector<int> clusterCounts(K, 0);


    // -------------------------------------------------
    // STEP 3: START EXECUTION TIMER
    // -------------------------------------------------

    auto executionStart = Clock::now();


    // -------------------------------------------------
    // OPTIMIZATION 1:
    // REUSE THREAD-LOCAL BUFFERS
    // -------------------------------------------------

    int requestedThreads = omp_get_max_threads();

    vector<vector<double>> localSums(
        requestedThreads,
        vector<double>(K * FEATURES, 0.0)
    );

    vector<vector<int>> localCounts(
        requestedThreads,
        vector<int>(K, 0)
    );


    // -------------------------------------------------
    // PROFILING VARIABLES
    // -------------------------------------------------

    double assignmentTime = 0.0;
    double accumulationTime = 0.0;
    double parallelRegionTime = 0.0;

    long long reductionTimeNs = 0;
    long long centroidUpdateTimeNs = 0;

    Clock::time_point phaseStart;

    int actualThreads = 0;


    // -------------------------------------------------
    // STEP 4: K-MEANS ITERATION
    // OPTIMIZATION 2:
    // MERGE PARALLEL REGIONS
    // -------------------------------------------------

    for (int iter = 0;
         iter < MAX_ITERATIONS;
         iter++) {

        iterations = iter + 1;

        Dataset newCentroids(
            K,
            Point(FEATURES, 0.0)
        );

        fill(
            clusterCounts.begin(),
            clusterCounts.end(),
            0
        );

        double maxShift = 0.0;


        // ---------------------------------------------
        // START PARALLEL REGION TIMER
        // ---------------------------------------------

        auto parallelStart = Clock::now();


        // ---------------------------------------------
        // ONE PARALLEL REGION
        // ---------------------------------------------

        #pragma omp parallel num_threads(requestedThreads) \
            shared(data, centroids, labels, localSums, \
                   localCounts, assignmentTime, \
                   accumulationTime, phaseStart, \
                   actualThreads)

        {

            int tid = omp_get_thread_num();


            // -----------------------------------------
            // DETERMINE ACTUAL THREAD COUNT
            // -----------------------------------------

            #pragma omp single
            {
                actualThreads = omp_get_num_threads();
            }


            // -----------------------------------------
            // RESET THREAD-LOCAL BUFFERS
            // -----------------------------------------

            fill(
                localSums[tid].begin(),
                localSums[tid].end(),
                0.0
            );

            fill(
                localCounts[tid].begin(),
                localCounts[tid].end(),
                0
            );


            // -----------------------------------------
            // STEP 4A: PARALLEL CLUSTER ASSIGNMENT
            // -----------------------------------------

            #pragma omp single
            {
                phaseStart = Clock::now();
            }

            #pragma omp for schedule(static)

            for (int i = 0;
                 i < static_cast<int>(data.size());
                 i++) {

                double minDistance = 1e100;
                int bestCluster = 0;

                for (int c = 0; c < K; c++) {

                    double distance =
                        euclideanDistance(
                            data[i],
                            centroids[c]
                        );

                    if (distance < minDistance) {

                        minDistance = distance;
                        bestCluster = c;
                    }
                }

                labels[i] = bestCluster;
            }

            // Implicit barrier at the end of omp for.
            // The following single records the phase time.

            #pragma omp single
            {
                assignmentTime +=
                    chrono::duration<double, milli>(
                        Clock::now() - phaseStart
                    ).count();
            }


            // -----------------------------------------
            // STEP 4B: THREAD-LOCAL ACCUMULATION
            // -----------------------------------------

            #pragma omp single
            {
                phaseStart = Clock::now();
            }

            #pragma omp for schedule(static)

            for (int i = 0;
                 i < static_cast<int>(data.size());
                 i++) {

                int cluster = labels[i];

                localCounts[tid][cluster]++;

                for (int j = 0; j < FEATURES; j++) {

                    localSums[tid][cluster * FEATURES + j]
                        += data[i][j];
                }
            }

            // Implicit barrier at the end of omp for.

            #pragma omp single
            {
                accumulationTime +=
                    chrono::duration<double, milli>(
                        Clock::now() - phaseStart
                    ).count();
            }

        }


        // ---------------------------------------------
        // TOTAL PARALLEL REGION TIME
        // ---------------------------------------------

        parallelRegionTime +=
            chrono::duration<double, milli>(
                Clock::now() - parallelStart
            ).count();


        // ---------------------------------------------
        // STEP 4C: REDUCE THREAD-LOCAL RESULTS
        // ---------------------------------------------

        auto reductionStart = Clock::now();

        for (int t = 0; t < actualThreads; t++) {

            for (int c = 0; c < K; c++) {

                clusterCounts[c] +=
                    localCounts[t][c];

                for (int j = 0; j < FEATURES; j++) {

                    newCentroids[c][j] +=
                        localSums[t][c * FEATURES + j];
                }
            }
        }

        auto reductionEnd = Clock::now();

        reductionTimeNs +=
            chrono::duration_cast<chrono::nanoseconds>(
                reductionEnd - reductionStart
            ).count();


        // ---------------------------------------------
        // STEP 4D: UPDATE CENTROIDS
        // STEP 4E: CHECK CONVERGENCE
        // ---------------------------------------------

        auto updateStart = Clock::now();

        for (int c = 0; c < K; c++) {

            if (clusterCounts[c] > 0) {

                for (int j = 0; j < FEATURES; j++) {

                    newCentroids[c][j] /=
                        clusterCounts[c];
                }
            }
            else {

                // Preserve old centroid for empty clusters
                newCentroids[c] = centroids[c];
            }
        }

        for (int c = 0; c < K; c++) {

            double shift =
                euclideanDistance(
                    centroids[c],
                    newCentroids[c]
                );

            maxShift = max(maxShift, shift);
        }

        centroids = newCentroids;

        auto updateEnd = Clock::now();

        centroidUpdateTimeNs +=
            chrono::duration_cast<chrono::nanoseconds>(
                updateEnd - updateStart
            ).count();

        if (maxShift < TOLERANCE) {

            converged = true;
            break;
        }
    }


    // -------------------------------------------------
    // STEP 5: STOP EXECUTION TIMER
    // -------------------------------------------------

    auto executionEnd = Clock::now();

    double executionTime =
        chrono::duration<double, milli>(
            executionEnd - executionStart
        ).count();


    // -------------------------------------------------
    // STEP 6: DISPLAY RESULTS
    // -------------------------------------------------

    cout << fixed << setprecision(6);

    cout << "\n===== K-MEANS OPENMP RESULTS ====="
         << endl;

    cout << "Dataset        : "
         << inputFile << endl;

    cout << "Customers      : "
         << data.size() << endl;

    cout << "Clusters       : "
         << K << endl;

    cout << "Iterations     : "
         << iterations << endl;

    cout << "Converged      : "
         << (converged ? "Yes" : "No") << endl;

    cout << "Threads        : "
         << actualThreads << endl;

    cout << "Execution time : "
         << executionTime << " ms" << endl;


    // -------------------------------------------------
    // PROFILING BREAKDOWN
    // -------------------------------------------------

    cout << "\n===== PROFILING BREAKDOWN ====="
         << endl;

    cout << "Assignment time       : "
         << assignmentTime
         << " ms" << endl;

    cout << "Accumulation time     : "
         << accumulationTime
         << " ms" << endl;

    cout << "Parallel region time  : "
         << parallelRegionTime
         << " ms" << endl;

    cout << "Reduction time        : "
         << reductionTimeNs / 1000.0
         << " us" << endl;

    cout << "Centroid update time  : "
         << centroidUpdateTimeNs / 1000.0
         << " us" << endl;


    // -------------------------------------------------
    // PROFILING INFORMATION
    // -------------------------------------------------

    cout << "\n===== PROFILING INFORMATION ====="
         << endl;

    cout << "Assignment and accumulation include "
         << "OpenMP synchronization time; measured with steady_clock."
         << endl;

    cout << "Parallel region includes buffer reset, "
         << "assignment, accumulation, and synchronization; "
         << "measured with steady_clock." << endl;

    cout << "Reduction and centroid update are accumulated "
         << "across all iterations." << endl;

    cout << "Profiling measurements are diagnostic and "
         << "not official benchmark results." << endl;


    // -------------------------------------------------
    // FINAL CENTROIDS
    // -------------------------------------------------

    cout << "\nFinal centroids:" << endl;

    for (int c = 0; c < K; c++) {

        cout << "Cluster " << c << ": ";

        for (int j = 0; j < FEATURES; j++) {

            cout << centroids[c][j] << " ";
        }

        cout << "| Customers: "
             << clusterCounts[c] << endl;
    }


    // -------------------------------------------------
    // STEP 7: SAVE CLUSTER ASSIGNMENTS
    // -------------------------------------------------

    ofstream output(
        "results/openmp_clusters.csv"
    );

    if (!output.is_open()) {

        cerr << "ERROR: Cannot create output file."
             << endl;

        return 1;
    }

    output << "CustomerIndex,Cluster\n";

    for (int i = 0;
         i < static_cast<int>(labels.size());
         i++) {

        output << i << ","
               << labels[i] << "\n";
    }

    output.close();

    cout << "\nCluster assignments saved to "
         << "results/openmp_clusters.csv"
         << endl;


    return 0;
}
