#include <iostream>
#include <omp.h>

int main() {
    std::cout << "OpenMP timer resolution: "
              << omp_get_wtick() * 1000000.0
              << " microseconds" << std::endl;

    return 0;
}
