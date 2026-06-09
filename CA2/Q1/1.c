
#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h> 
#include <time.h>     
#include <math.h>     
#include <float.h>    
#include <pmmintrin.h> 
#include <xmmintrin.h> 
#include <emmintrin.h> 



#define ARRAY_SIZE (1024 * 1024 * 64)


void generate_random_floats_inplace(float *arr, size_t n) {
    
    srand((unsigned int)time(NULL));
    for (size_t i = 0; i < n; ++i) {
        
        arr[i] = (float)rand() / (float)RAND_MAX;
    }
}


float serial_variance(float *arr, size_t n) {
    
    float sum_x0 = 0.0f, sum_x1 = 0.0f, sum_x2 = 0.0f, sum_x3 = 0.0f;
    float sum_x_sq0 = 0.0f, sum_x_sq1 = 0.0f, sum_x_sq2 = 0.0f, sum_x_sq3 = 0.0f;

    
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

    
    
    
    float sum_x = (sum_x0 + sum_x1) + (sum_x2 + sum_x3);
    float sum_x_sq = (sum_x_sq0 + sum_x_sq1) + (sum_x_sq2 + sum_x_sq3);
    
    
    double mean = (double)sum_x / n;
    double mean_sq = (double)sum_x_sq / n;
    
    return (float)(mean_sq - (mean * mean));
}




__attribute__((target("sse3")))
float sse3_variance(float *arr, size_t n) {
    
    __m128 sse_sum_x = _mm_setzero_ps();
    __m128 sse_sum_x_sq = _mm_setzero_ps();

    
    for (size_t i = 0; i < n; i += 4) {
        
        __m128 v_float = _mm_load_ps(&arr[i]);

        
        sse_sum_x = _mm_add_ps(sse_sum_x, v_float);

        
        __m128 v_float_sq = _mm_mul_ps(v_float, v_float);

        
        sse_sum_x_sq = _mm_add_ps(sse_sum_x_sq, v_float_sq);
    }

    
    
    
    sse_sum_x = _mm_hadd_ps(sse_sum_x, sse_sum_x);
    sse_sum_x_sq = _mm_hadd_ps(sse_sum_x_sq, sse_sum_x_sq);
    
    
    sse_sum_x = _mm_hadd_ps(sse_sum_x, sse_sum_x);
    sse_sum_x_sq = _mm_hadd_ps(sse_sum_x_sq, sse_sum_x_sq);

    
    
    float sum_x = _mm_cvtss_f32(sse_sum_x);
    float sum_x_sq = _mm_cvtss_f32(sse_sum_x_sq);

    
    double mean = (double)sum_x / n;
    double mean_sq = (double)sum_x_sq / n;

    return (float)(mean_sq - (mean * mean));
}


int main() {
    size_t n = ARRAY_SIZE;
    size_t alignment = 16; 
    float *data = NULL;

    
    if (posix_memalign((void **)&data, alignment, n * sizeof(float)) != 0) {
        fprintf(stderr, "Failed to allocate aligned memory!\n");
        return 1;
    }

    printf("Generating %zu random floats (%.1f MB)...\n", n, (n * sizeof(float)) / (1024.0 * 1024.0));
    generate_random_floats_inplace(data, n);
    printf("Generation complete.\n\n");

    struct timespec start, end;
    double time_s, time_p;
    float var_s, var_p;

    
    printf("Running Serial Calculation...\n");
    clock_gettime(CLOCK_MONOTONIC, &start);
    var_s = serial_variance(data, n);
    clock_gettime(CLOCK_MONOTONIC, &end);
    time_s = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;

    
    printf("Running Parallel (SSE3) Calculation...\n");
    clock_gettime(CLOCK_MONOTONIC, &start);
    var_p = sse3_variance(data, n);
    clock_gettime(CLOCK_MONOTONIC, &end);
    time_p = (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9;
    printf("Calculations complete.\n\n");

    
    printf("--- Results ---\n");
    printf("Array Size:        %zu\n", n);
    printf("Serial Variance:   %.10f\n", var_s);
    printf("Parallel Variance: %.10f\n", var_p);
    printf("\n");
    printf("Serial Time:       %.6f s\n", time_s);
    printf("Parallel Time:     %.6f s\n", time_p);
    printf("\n");
    printf("Speedup:           %.2fx\n", time_s / time_p);
    printf("\n");

 
    

    
    free(data);
    return 0;
}