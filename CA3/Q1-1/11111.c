#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h> 
#include <time.h>     
#include <math.h>     
#include <float.h>    
#include <pmmintrin.h> 
#include <xmmintrin.h> 
#include <emmintrin.h> 
#include <omp.h>

#define ARRAY_SIZE (1024 * 1024 * 64)



void generate_random_floats_inplace(float *arr, size_t n) {
    srand((unsigned int)time(NULL));
    for (size_t i = 0; i < n; ++i) {
        arr[i] = (float)rand() / (float)RAND_MAX;
    }
}

// --- 1. Serial Implementation ---

float serial_variance(float *arr, size_t n) {
    double sum_x0 = 0.0, sum_x1 = 0.0, sum_x2 = 0.0, sum_x3 = 0.0;
    double sum_x_sq0 = 0.0, sum_x_sq1 = 0.0, sum_x_sq2 = 0.0, sum_x_sq3 = 0.0;

    for (size_t i = 0; i < n; i += 4) {
        float x0 = arr[i+0];
        float x1 = arr[i+1];
        float x2 = arr[i+2];
        float x3 = arr[i+3];

        sum_x0 += x0;
        sum_x1 += x1;
        sum_x2 += x2;
        sum_x3 += x3;

        sum_x_sq0 += x0 * x0;
        sum_x_sq1 += x1 * x1;
        sum_x_sq2 += x2 * x2;
        sum_x_sq3 += x3 * x3;
    }

    double sum_x = (sum_x0 + sum_x1) + (sum_x2 + sum_x3);
    double sum_x_sq = (sum_x_sq0 + sum_x_sq1) + (sum_x_sq2 + sum_x_sq3);
    
    double mean = sum_x / n;
    double mean_sq = sum_x_sq / n;
    
    return (float)(mean_sq - (mean * mean));
}

// --- 2. SSE3 SIMD Implementation ---

__attribute__((target("sse3")))
float sse3_variance(float *arr, size_t n) {
    
    __m128d sum_x_lo = _mm_setzero_pd(); 
    __m128d sum_x_hi = _mm_setzero_pd();
    
   
    __m128d sum_sq_lo = _mm_setzero_pd();
    __m128d sum_sq_hi = _mm_setzero_pd();

    for (size_t i = 0; i < n; i += 4) {
        // Load 4 floats
        __m128 v_float = _mm_load_ps(&arr[i]);

        
        __m128d v_dbl_lo = _mm_cvtps_pd(v_float);
        
        
        __m128d v_dbl_hi = _mm_cvtps_pd(_mm_movehl_ps(v_float, v_float));

      
        sum_x_lo = _mm_add_pd(sum_x_lo, v_dbl_lo);
        sum_x_hi = _mm_add_pd(sum_x_hi, v_dbl_hi);

       
        __m128d v_sq_lo = _mm_mul_pd(v_dbl_lo, v_dbl_lo);
        __m128d v_sq_hi = _mm_mul_pd(v_dbl_hi, v_dbl_hi);

        sum_sq_lo = _mm_add_pd(sum_sq_lo, v_sq_lo);
        sum_sq_hi = _mm_add_pd(sum_sq_hi, v_sq_hi);
    }

   
    __m128d total_sum_x = _mm_add_pd(sum_x_lo, sum_x_hi);
    __m128d total_sum_sq = _mm_add_pd(sum_sq_lo, sum_sq_hi);

    // Horizontal add within the vectors
    total_sum_x = _mm_hadd_pd(total_sum_x, total_sum_x);
    total_sum_sq = _mm_hadd_pd(total_sum_sq, total_sum_sq);

    // Extract scalar doubles
    double sum_x = _mm_cvtsd_f64(total_sum_x);
    double sum_x_sq = _mm_cvtsd_f64(total_sum_sq);

    double mean = sum_x / n;
    double mean_sq = sum_x_sq / n;

    return (float)(mean_sq - (mean * mean));
}

// --- 3. Pure OpenMP Implementation ---

float omp_variance(float *arr, size_t n) {
    double global_sum_x = 0.0;
    double global_sum_x_sq = 0.0;

    #pragma omp parallel reduction(+:global_sum_x, global_sum_x_sq)
    {
        // Thread-local accumulators in DOUBLE
        double t_sum_x0 = 0.0, t_sum_x1 = 0.0, t_sum_x2 = 0.0, t_sum_x3 = 0.0;
        double t_sum_sq0 = 0.0, t_sum_sq1 = 0.0, t_sum_sq2 = 0.0, t_sum_sq3 = 0.0;

        #pragma omp for
        for (size_t i = 0; i < n; i += 4) {
            float x0 = arr[i+0];
            float x1 = arr[i+1];
            float x2 = arr[i+2];
            float x3 = arr[i+3];

            t_sum_x0 += x0;
            t_sum_x1 += x1;
            t_sum_x2 += x2;
            t_sum_x3 += x3;

            t_sum_sq0 += x0 * x0;
            t_sum_sq1 += x1 * x1;
            t_sum_sq2 += x2 * x2;
            t_sum_sq3 += x3 * x3;
        }

        // Combine local unrolled sums
        global_sum_x += (t_sum_x0 + t_sum_x1) + (t_sum_x2 + t_sum_x3);
        global_sum_x_sq += (t_sum_sq0 + t_sum_sq1) + (t_sum_sq2 + t_sum_sq3);
    }

    double mean = global_sum_x / n;
    double mean_sq = global_sum_x_sq / n;

    return (float)(mean_sq - (mean * mean));
}

// --- 4. Hybrid (OpenMP + SSE3) Implementation ---

__attribute__((target("sse3")))
float omp_sse3_variance(float *arr, size_t n) {
    double global_sum_x = 0.0;
    double global_sum_x_sq = 0.0;

    #pragma omp parallel reduction(+:global_sum_x, global_sum_x_sq)
    {
        
        __m128d sum_x_lo = _mm_setzero_pd(); 
        __m128d sum_x_hi = _mm_setzero_pd();
        __m128d sum_sq_lo = _mm_setzero_pd();
        __m128d sum_sq_hi = _mm_setzero_pd();

        #pragma omp for
        for (size_t i = 0; i < n; i += 4) {
            __m128 v_float = _mm_load_ps(&arr[i]);
            
            // Convert to doubles
            __m128d v_dbl_lo = _mm_cvtps_pd(v_float);
            __m128d v_dbl_hi = _mm_cvtps_pd(_mm_movehl_ps(v_float, v_float));

            // Accumulate
            sum_x_lo = _mm_add_pd(sum_x_lo, v_dbl_lo);
            sum_x_hi = _mm_add_pd(sum_x_hi, v_dbl_hi);

            // Square and accumulate
            __m128d v_sq_lo = _mm_mul_pd(v_dbl_lo, v_dbl_lo);
            __m128d v_sq_hi = _mm_mul_pd(v_dbl_hi, v_dbl_hi);
            
            sum_sq_lo = _mm_add_pd(sum_sq_lo, v_sq_lo);
            sum_sq_hi = _mm_add_pd(sum_sq_hi, v_sq_hi);
        }

        // Reduce thread-local vectors to scalar
        __m128d total_sum_x = _mm_add_pd(sum_x_lo, sum_x_hi);
        __m128d total_sum_sq = _mm_add_pd(sum_sq_lo, sum_sq_hi);
        
        total_sum_x = _mm_hadd_pd(total_sum_x, total_sum_x);
        total_sum_sq = _mm_hadd_pd(total_sum_sq, total_sum_sq);

        global_sum_x += _mm_cvtsd_f64(total_sum_x);
        global_sum_x_sq += _mm_cvtsd_f64(total_sum_sq);
    }

    double mean = global_sum_x / n;
    double mean_sq = global_sum_x_sq / n;

    return (float)(mean_sq - (mean * mean));
}


int main() {
    size_t n = ARRAY_SIZE;
    size_t alignment = 16; 
    float *data = NULL;

    // Allocation
    if (posix_memalign((void **)&data, alignment, n * sizeof(float)) != 0) {
        fprintf(stderr, "Failed to allocate aligned memory!\n");
        return 1;
    }

    printf("Generating %zu random floats (%.1f MB)...\n", n, (n * sizeof(float)) / (1024.0 * 1024.0));
    generate_random_floats_inplace(data, n);
    printf("Generation complete.\n\n");

    struct timespec start, end;
    double time_serial, time_sse, time_omp, time_hybrid;
    float var_serial, var_sse, var_omp, var_hybrid;

    // 1. Serial
    printf("Running Serial Calculation...\n");
    clock_gettime(CLOCK_MONOTONIC, &start);
    var_serial = serial_variance(data, n);
    clock_gettime(CLOCK_MONOTONIC, &end);
    time_serial = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

    // 2. SSE3
    printf("Running Parallel (SSE3) Calculation...\n");
    clock_gettime(CLOCK_MONOTONIC, &start);
    var_sse = sse3_variance(data, n);
    clock_gettime(CLOCK_MONOTONIC, &end);
    time_sse = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

    // 3. OpenMP
    printf("Running Parallel (OpenMP) Calculation...\n");
    clock_gettime(CLOCK_MONOTONIC, &start);
    var_omp = omp_variance(data, n);
    clock_gettime(CLOCK_MONOTONIC, &end);
    time_omp = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

    // 4. Hybrid (OpenMP + SSE3)
    printf("Running Parallel (Hybrid: OpenMP + SSE3) Calculation...\n");
    clock_gettime(CLOCK_MONOTONIC, &start);
    var_hybrid = omp_sse3_variance(data, n);
    clock_gettime(CLOCK_MONOTONIC, &end);
    time_hybrid = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

    printf("Calculations complete.\n\n");

    // Results Reporting
    printf("--- Results ---\n");
    printf("Array Size:          %zu\n", n);
    printf("Serial Variance:     %.10f\n", var_serial);
    printf("SSE3 Variance:       %.10f\n", var_sse);
    printf("OpenMP Variance:     %.10f\n", var_omp);
    printf("Hybrid Variance:     %.10f\n", var_hybrid);
    printf("\n");
    printf("Serial Time:         %.6f s\n", time_serial);
    printf("SSE3 Time:           %.6f s\n", time_sse);
    printf("OpenMP Time:         %.6f s\n", time_omp);
    printf("Hybrid Time:         %.6f s\n", time_hybrid);
    printf("\n");
    printf("--- Speedup (Baseline: Serial) ---\n");
    printf("SSE3 Speedup:        %.2fx\n", time_serial / time_sse);
    printf("OpenMP Speedup:      %.2fx\n", time_serial / time_omp);
    printf("Hybrid Speedup:      %.2fx\n", time_serial / time_hybrid);
    printf("\n");

    free(data);
    return 0;
}