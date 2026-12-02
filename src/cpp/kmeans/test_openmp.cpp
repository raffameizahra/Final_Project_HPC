
#include <iostream>
#include <omp.h>

int main() {
    std::cout << "OPENMP TEST\n";
    std::cout << "Available processors: "
              << omp_get_num_procs() << "\n";

    #pragma omp parallel
    {
        #pragma omp critical
        {
            std::cout << "Hello from thread "
                      << omp_get_thread_num()
                      << " of "
                      << omp_get_num_threads()
                      << "\n";
        }
    }

    return 0;
}
