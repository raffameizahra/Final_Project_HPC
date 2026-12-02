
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

    auto start =
        chrono::high_resolution_clock::now();


    // -------------------------------------------------
    // OPTIMIZATION 1:
    // REUSE THREAD-LOCAL BUFFERS
    // -------------------------------------------------

    int threadCount = omp_get_max_threads();

    vector<vector<double>> localSums(
        threadCount,
        vector<double>(K * FEATURES, 0.0)
    );

    vector<vector<int>> localCounts(
        threadCount,
        vector<int>(K, 0)
    );


    // -------------------------------------------------
    // STEP 4: K-MEANS ITERATION
    // OPTIMIZATION 2:
    // MERGE PARALLEL REGIONS
    // -------------------------------------------------

    double parallelMs = 0.0;
    double reductionMs = 0.0;
    double updateMs = 0.0;
    double convergenceMs = 0.0;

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
        // ONE PARALLEL REGION
        // ---------------------------------------------

        auto parallelStart = chrono::steady_clock::now();

        #pragma omp parallel num_threads(threadCount) \
            shared(data, centroids, labels, localSums, localCounts)
        {

            int tid = omp_get_thread_num();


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


            // Implicit barrier:
            // All cluster assignments must finish
            // before accumulation starts.


            // -----------------------------------------
            // STEP 4B: THREAD-LOCAL ACCUMULATION
            // -----------------------------------------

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

            // Implicit barrier:
            // All accumulation must finish before
            // the parallel region ends.
        }

        auto parallelEnd = chrono::steady_clock::now();
        parallelMs += chrono::duration<double, milli>(parallelEnd - parallelStart).count();

        auto reductionStart = chrono::steady_clock::now();

        // ---------------------------------------------
        // STEP 4C: REDUCE THREAD-LOCAL RESULTS
        // ---------------------------------------------

        for (int t = 0; t < threadCount; t++) {

            for (int c = 0; c < K; c++) {

                clusterCounts[c] +=
                    localCounts[t][c];

                for (int j = 0; j < FEATURES; j++) {

                    newCentroids[c][j] +=
                        localSums[t][c * FEATURES + j];
                }
            }
        }

        auto reductionEnd = chrono::steady_clock::now();
        reductionMs += chrono::duration<double, milli>(reductionEnd - reductionStart).count();

        auto updateStart = chrono::steady_clock::now();

        // ---------------------------------------------
        // STEP 4D: UPDATE CENTROIDS
        // ---------------------------------------------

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

        auto updateEnd = chrono::steady_clock::now();
        updateMs += chrono::duration<double, milli>(updateEnd - updateStart).count();

        auto convergenceStart = chrono::steady_clock::now();

        // ---------------------------------------------
        // STEP 4E: CHECK CONVERGENCE
        // ---------------------------------------------

        for (int c = 0; c < K; c++) {

            double shift =
                euclideanDistance(
                    centroids[c],
                    newCentroids[c]
                );

            maxShift = max(maxShift, shift);
        }

        auto convergenceEnd = chrono::steady_clock::now();
        convergenceMs += chrono::duration<double, milli>(convergenceEnd - convergenceStart).count();

        centroids = newCentroids;

        if (maxShift < TOLERANCE) {

            converged = true;
            break;
        }
    }


    // -------------------------------------------------
    // STEP 5: STOP EXECUTION TIMER
    // -------------------------------------------------

    auto end =
        chrono::high_resolution_clock::now();

    double executionTime =
        chrono::duration<double, milli>(
            end - start
        ).count();


    // -------------------------------------------------
    // STEP 6: DISPLAY RESULTS
    // -------------------------------------------------

    cout << fixed << setprecision(9);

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
         << threadCount << endl;

    cout << "Execution time : "
         << executionTime << " ms" << endl;

    cout << "\n===== OPENMP PROFILING =====" << endl;
    cout << "Parallel region : " << parallelMs << " ms" << endl;
    cout << "Reduction       : " << reductionMs << " ms" << endl;
    cout << "Centroid update : " << updateMs << " ms" << endl;
    cout << "Convergence     : " << convergenceMs << " ms" << endl;
    cout << "Measured stages : "
         << parallelMs + reductionMs + updateMs + convergenceMs
         << " ms" << endl;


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
