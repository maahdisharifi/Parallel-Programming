#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <immintrin.h> 
#include <pmmintrin.h> 
#include <omp.h> 
#include <opencv2/opencv.hpp>

// --- Constants ---
const float KERNEL_GAUSSIAN[9] = {
    1.0f, 2.0f, 1.0f,
    2.0f, 4.0f, 2.0f,
    1.0f, 2.0f, 1.0f
};
const float GAUSSIAN_NORM = 16.0f; 

const float KERNEL_SOBEL_X[9] = {
    -1.0f, 0.0f, 1.0f,
    -2.0f, 0.0f, 2.0f,
    -1.0f, 0.0f, 1.0f
};

const float KERNEL_SOBEL_Y[9] = {
    -1.0f, -2.0f, -1.0f,
     0.0f,  0.0f,  0.0f,
     1.0f,  2.0f,  1.0f
};

// ---------------------------------------------------------
// 1. SERIAL HELPERS AND IMPLEMENTATION 
// ---------------------------------------------------------

inline float convolve_3x3_serial(const cv::Mat& src, int x, int y, const float* kernel, float norm = 1.0f) {
    float sum = 0.0f;
    int k_idx = 0;

    if (src.type() == CV_8U) {
        for (int j = -1; j <= 1; ++j) {
            const uint8_t* row_ptr = src.ptr<uint8_t>(y + j);
            for (int i = -1; i <= 1; ++i) {
                sum += (float)row_ptr[x + i] * kernel[k_idx++];
            }
        }
    } else { 
        for (int j = -1; j <= 1; ++j) {
            const float* row_ptr = src.ptr<float>(y + j);
            for (int i = -1; i <= 1; ++i) {
                sum += row_ptr[x + i] * kernel[k_idx++];
            }
        }
    }
    return sum / norm;
}

void gaussianSerial(const cv::Mat& src_u8, cv::Mat& dst_f) {
    CV_Assert(src_u8.type() == CV_8U && dst_f.type() == CV_32F);
    const int width = src_u8.cols;
    const int height = src_u8.rows;
    const int stop_x = width - 2; 
    dst_f.setTo(0.0f);

    for (int y = 1; y < height - 1; ++y) {
        int x = 1;
        for (; x <= stop_x - 3; x += 4) {
            dst_f.at<float>(y, x)   = convolve_3x3_serial(src_u8, x,   y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
            dst_f.at<float>(y, x+1) = convolve_3x3_serial(src_u8, x+1, y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
            dst_f.at<float>(y, x+2) = convolve_3x3_serial(src_u8, x+2, y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
            dst_f.at<float>(y, x+3) = convolve_3x3_serial(src_u8, x+3, y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
        }
        for (; x <= stop_x; ++x) {
            dst_f.at<float>(y, x) = convolve_3x3_serial(src_u8, x, y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
        }
    }
}

void sobelXSerial(const cv::Mat& src_f, cv::Mat& dst_f) {
    CV_Assert(src_f.type() == CV_32F && dst_f.type() == CV_32F);
    const int width = src_f.cols;
    const int height = src_f.rows;
    const int stop_x = width - 2;
    dst_f.setTo(0.0f);

    for (int y = 1; y < height - 1; ++y) {
        int x = 1;
        for (; x <= stop_x - 3; x += 4) {
            dst_f.at<float>(y, x)   = convolve_3x3_serial(src_f, x,   y, KERNEL_SOBEL_X);
            dst_f.at<float>(y, x+1) = convolve_3x3_serial(src_f, x+1, y, KERNEL_SOBEL_X);
            dst_f.at<float>(y, x+2) = convolve_3x3_serial(src_f, x+2, y, KERNEL_SOBEL_X);
            dst_f.at<float>(y, x+3) = convolve_3x3_serial(src_f, x+3, y, KERNEL_SOBEL_X);
        }
        for (; x <= stop_x; ++x) {
            dst_f.at<float>(y, x) = convolve_3x3_serial(src_f, x, y, KERNEL_SOBEL_X);
        }
    }
}

void sobelYSerial(const cv::Mat& src_f, cv::Mat& dst_f) {
    CV_Assert(src_f.type() == CV_32F && dst_f.type() == CV_32F);
    const int width = src_f.cols;
    const int height = src_f.rows;
    const int stop_x = width - 2;
    dst_f.setTo(0.0f);

    for (int y = 1; y < height - 1; ++y) {
        int x = 1;
        for (; x <= stop_x - 3; x += 4) {
            dst_f.at<float>(y, x)   = convolve_3x3_serial(src_f, x,   y, KERNEL_SOBEL_Y);
            dst_f.at<float>(y, x+1) = convolve_3x3_serial(src_f, x+1, y, KERNEL_SOBEL_Y);
            dst_f.at<float>(y, x+2) = convolve_3x3_serial(src_f, x+2, y, KERNEL_SOBEL_Y);
            dst_f.at<float>(y, x+3) = convolve_3x3_serial(src_f, x+3, y, KERNEL_SOBEL_Y);
        }
        for (; x <= stop_x; ++x) {
            dst_f.at<float>(y, x) = convolve_3x3_serial(src_f, x, y, KERNEL_SOBEL_Y);
        }
    }
}

void magnitudeSerial(const cv::Mat& edge_x_f, const cv::Mat& edge_y_f, cv::Mat& dst_u8) {
    CV_Assert(edge_x_f.type() == CV_32F && edge_y_f.type() == CV_32F && dst_u8.type() == CV_8U);
    const int width = edge_x_f.cols;
    const int height = edge_x_f.rows;
    dst_u8.setTo(0);

    for (int y = 0; y < height; ++y) {
        const float* x_ptr = edge_x_f.ptr<float>(y);
        const float* y_ptr = edge_y_f.ptr<float>(y);
        uint8_t* dst_ptr = dst_u8.ptr<uint8_t>(y);

        for (int x = 0; x < width; ++x) {
            float ex = x_ptr[x];
            float ey = y_ptr[x];
            float mag = sqrtf(ex * ex + ey * ey);
            if (mag > 255.0f) mag = 255.0f;
            dst_ptr[x] = (uint8_t)mag;
        }
    }
}

// ---------------------------------------------------------
// 2. SIMD (SSE3) IMPLEMENTATION
// ---------------------------------------------------------

template <typename T_in>
void convolve_3x3_parallel(const cv::Mat& src, cv::Mat& dst_f, const float* kernel, float norm = 1.0f) {
    const int width = src.cols;
    const int height = src.rows;
    const int num_pixels_to_process = width - 2;
    const int stop_x_4 = 1 + (num_pixels_to_process / 4) * 4; 
    const int stop_x_total = 1 + num_pixels_to_process;       

    const __m128 k0 = _mm_set1_ps(kernel[0]);
    const __m128 k1 = _mm_set1_ps(kernel[1]);
    const __m128 k2 = _mm_set1_ps(kernel[2]);
    const __m128 k3 = _mm_set1_ps(kernel[3]);
    const __m128 k4 = _mm_set1_ps(kernel[4]);
    const __m128 k5 = _mm_set1_ps(kernel[5]);
    const __m128 k6 = _mm_set1_ps(kernel[6]);
    const __m128 k7 = _mm_set1_ps(kernel[7]);
    const __m128 k8 = _mm_set1_ps(kernel[8]);
    const __m128 v_norm = _mm_set1_ps(norm); 
    const __m128 v_zero = _mm_setzero_ps();  

    dst_f.setTo(0.0f);

    for (int y = 1; y < height - 1; ++y) {
        float* dst_ptr = dst_f.ptr<float>(y);
        
        int x = 1;
        for (; x < stop_x_4; x += 4) {
            __m128 sum = v_zero;

            for (int j = -1; j <= 1; ++j) {
                const T_in* row_ptr = src.ptr<T_in>(y + j);
                
                __m128 p_neg1, p_zero, p_pos1;

                if (std::is_same<T_in, uint8_t>::value) {
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(row_ptr);
                    p_neg1 = _mm_set_ps((float)p[x+2], (float)p[x+1], (float)p[x], (float)p[x-1]);
                    p_zero = _mm_set_ps((float)p[x+3], (float)p[x+2], (float)p[x+1], (float)p[x]);
                    p_pos1 = _mm_set_ps((float)p[x+4], (float)p[x+3], (float)p[x+2], (float)p[x+1]);
                } else { 
                    const float* p = reinterpret_cast<const float*>(row_ptr);
                    p_neg1 = _mm_loadu_ps(p + x - 1); 
                    p_zero = _mm_loadu_ps(p + x);
                    p_pos1 = _mm_loadu_ps(p + x + 1);
                }

                if (j == -1) {
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_neg1, k0)); 
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_zero, k1));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_pos1, k2));
                }
                else if (j == 0) {
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_neg1, k3));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_zero, k4));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_pos1, k5));
                }
                else { 
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_neg1, k6));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_zero, k7));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_pos1, k8));
                }
            }
            sum = _mm_div_ps(sum, v_norm); 
            _mm_storeu_ps(dst_ptr + x, sum); 
        }

        for (; x < stop_x_total; ++x) {
            dst_ptr[x] = convolve_3x3_serial(src, x, y, kernel, norm);
        }
    }
}

void gaussianParallel(const cv::Mat& src_u8, cv::Mat& dst_f) {
    convolve_3x3_parallel<uint8_t>(src_u8, dst_f, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
}

void sobelXParallel(const cv::Mat& src_f, cv::Mat& dst_f) {
    convolve_3x3_parallel<float>(src_f, dst_f, KERNEL_SOBEL_X);
}

void sobelYParallel(const cv::Mat& src_f, cv::Mat& dst_f) {
    convolve_3x3_parallel<float>(src_f, dst_f, KERNEL_SOBEL_Y);
}

void magnitudeParallel(const cv::Mat& edge_x_f, const cv::Mat& edge_y_f, cv::Mat& dst_u8) {
    CV_Assert(edge_x_f.type() == CV_32F && edge_y_f.type() == CV_32F && dst_u8.type() == CV_8U);
    const int width = edge_x_f.cols;
    const int height = edge_x_f.rows;
    const int stop_x_4 = (width / 4) * 4;
    
    const __m128 v_zero = _mm_setzero_ps(); 
    const __m128i v_zero_i = _mm_setzero_si128(); 
    const __m128 v_255 = _mm_set1_ps(255.0f);

    dst_u8.setTo(0);

    for (int y = 0; y < height; ++y) {
        const float* x_ptr = edge_x_f.ptr<float>(y);
        const float* y_ptr = edge_y_f.ptr<float>(y);
        uint8_t* dst_ptr = dst_u8.ptr<uint8_t>(y);

        int x = 0;
        for (; x < stop_x_4; x += 4) {
            __m128 v_ex = _mm_loadu_ps(x_ptr + x);
            __m128 v_ey = _mm_loadu_ps(y_ptr + x);
            
            __m128 v_ex2 = _mm_mul_ps(v_ex, v_ex);
            __m128 v_ey2 = _mm_mul_ps(v_ey, v_ey);
            
            __m128 v_sum_sq = _mm_add_ps(v_ex2, v_ey2);
            __m128 v_mag = _mm_sqrt_ps(v_sum_sq); 
            
            v_mag = _mm_max_ps(v_zero, v_mag); 
            v_mag = _mm_min_ps(v_255, v_mag); 
            
            __m128i v_mag_i = _mm_cvttps_epi32(v_mag); 
            __m128i v_mag_16 = _mm_packs_epi32(v_mag_i, v_zero_i);     
            __m128i v_mag_8 = _mm_packus_epi16(v_mag_16, v_zero_i); 
            
            *(int*)(dst_ptr + x) = _mm_cvtsi128_si32(v_mag_8); 
        }
        
        for (; x < width; ++x) {
            float ex = x_ptr[x];
            float ey = y_ptr[x];
            float mag = sqrtf(ex * ex + ey * ey);
            if (mag > 255.0f) mag = 255.0f;
            if (mag < 0.0f) mag = 0.0f; 
            dst_ptr[x] = (uint8_t)mag;
        }
    }
}

// ---------------------------------------------------------
// 3. OPENMP ONLY IMPLEMENTATION 
// ---------------------------------------------------------
// This uses purely Serial logic (convolve_3x3_serial) but distributes loops via OpenMP.

void gaussianOpenMP(const cv::Mat& src_u8, cv::Mat& dst_f) {
    CV_Assert(src_u8.type() == CV_8U && dst_f.type() == CV_32F);
    const int width = src_u8.cols;
    const int height = src_u8.rows;
    const int stop_x = width - 2;
    dst_f.setTo(0.0f);

    #pragma omp parallel for
    for (int y = 1; y < height - 1; ++y) {
        int x = 1;
        
        for (; x <= stop_x - 3; x += 4) {
            dst_f.at<float>(y, x)   = convolve_3x3_serial(src_u8, x,   y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
            dst_f.at<float>(y, x+1) = convolve_3x3_serial(src_u8, x+1, y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
            dst_f.at<float>(y, x+2) = convolve_3x3_serial(src_u8, x+2, y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
            dst_f.at<float>(y, x+3) = convolve_3x3_serial(src_u8, x+3, y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
        }
        for (; x <= stop_x; ++x) {
            dst_f.at<float>(y, x) = convolve_3x3_serial(src_u8, x, y, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
        }
    }
}

void sobelXOpenMP(const cv::Mat& src_f, cv::Mat& dst_f) {
    CV_Assert(src_f.type() == CV_32F && dst_f.type() == CV_32F);
    const int width = src_f.cols;
    const int height = src_f.rows;
    const int stop_x = width - 2;
    dst_f.setTo(0.0f);

    #pragma omp parallel for
    for (int y = 1; y < height - 1; ++y) {
        int x = 1;
        for (; x <= stop_x - 3; x += 4) {
            dst_f.at<float>(y, x)   = convolve_3x3_serial(src_f, x,   y, KERNEL_SOBEL_X);
            dst_f.at<float>(y, x+1) = convolve_3x3_serial(src_f, x+1, y, KERNEL_SOBEL_X);
            dst_f.at<float>(y, x+2) = convolve_3x3_serial(src_f, x+2, y, KERNEL_SOBEL_X);
            dst_f.at<float>(y, x+3) = convolve_3x3_serial(src_f, x+3, y, KERNEL_SOBEL_X);
        }
        for (; x <= stop_x; ++x) {
            dst_f.at<float>(y, x) = convolve_3x3_serial(src_f, x, y, KERNEL_SOBEL_X);
        }
    }
}

void sobelYOpenMP(const cv::Mat& src_f, cv::Mat& dst_f) {
    CV_Assert(src_f.type() == CV_32F && dst_f.type() == CV_32F);
    const int width = src_f.cols;
    const int height = src_f.rows;
    const int stop_x = width - 2;
    dst_f.setTo(0.0f);

    #pragma omp parallel for
    for (int y = 1; y < height - 1; ++y) {
        int x = 1;
        for (; x <= stop_x - 3; x += 4) {
            dst_f.at<float>(y, x)   = convolve_3x3_serial(src_f, x,   y, KERNEL_SOBEL_Y);
            dst_f.at<float>(y, x+1) = convolve_3x3_serial(src_f, x+1, y, KERNEL_SOBEL_Y);
            dst_f.at<float>(y, x+2) = convolve_3x3_serial(src_f, x+2, y, KERNEL_SOBEL_Y);
            dst_f.at<float>(y, x+3) = convolve_3x3_serial(src_f, x+3, y, KERNEL_SOBEL_Y);
        }
        for (; x <= stop_x; ++x) {
            dst_f.at<float>(y, x) = convolve_3x3_serial(src_f, x, y, KERNEL_SOBEL_Y);
        }
    }
}

void magnitudeOpenMP(const cv::Mat& edge_x_f, const cv::Mat& edge_y_f, cv::Mat& dst_u8) {
    CV_Assert(edge_x_f.type() == CV_32F && edge_y_f.type() == CV_32F && dst_u8.type() == CV_8U);
    const int width = edge_x_f.cols;
    const int height = edge_x_f.rows;
    dst_u8.setTo(0);

    #pragma omp parallel for
    for (int y = 0; y < height; ++y) {
        const float* x_ptr = edge_x_f.ptr<float>(y);
        const float* y_ptr = edge_y_f.ptr<float>(y);
        uint8_t* dst_ptr = dst_u8.ptr<uint8_t>(y);

        for (int x = 0; x < width; ++x) {
            float ex = x_ptr[x];
            float ey = y_ptr[x];
            float mag = sqrtf(ex * ex + ey * ey);
            if (mag > 255.0f) mag = 255.0f;
            dst_ptr[x] = (uint8_t)mag;
        }
    }
}

// ---------------------------------------------------------
// 4. HYBRID IMPLEMENTATION (OpenMP + SIMD) 
// ---------------------------------------------------------
// This uses OpenMP to distribute rows, and SIMD intrinsics within the rows.

template <typename T_in>
void convolve_3x3_hybrid(const cv::Mat& src, cv::Mat& dst_f, const float* kernel, float norm = 1.0f) {
    const int width = src.cols;
    const int height = src.rows;
    const int num_pixels_to_process = width - 2;
    const int stop_x_4 = 1 + (num_pixels_to_process / 4) * 4; 
    const int stop_x_total = 1 + num_pixels_to_process;       

    
    const __m128 k0 = _mm_set1_ps(kernel[0]);
    const __m128 k1 = _mm_set1_ps(kernel[1]);
    const __m128 k2 = _mm_set1_ps(kernel[2]);
    const __m128 k3 = _mm_set1_ps(kernel[3]);
    const __m128 k4 = _mm_set1_ps(kernel[4]);
    const __m128 k5 = _mm_set1_ps(kernel[5]);
    const __m128 k6 = _mm_set1_ps(kernel[6]);
    const __m128 k7 = _mm_set1_ps(kernel[7]);
    const __m128 k8 = _mm_set1_ps(kernel[8]);
    const __m128 v_norm = _mm_set1_ps(norm); 
    const __m128 v_zero = _mm_setzero_ps();  

    dst_f.setTo(0.0f);

    #pragma omp parallel for
    for (int y = 1; y < height - 1; ++y) {
        float* dst_ptr = dst_f.ptr<float>(y);
        
        int x = 1;
        for (; x < stop_x_4; x += 4) {
            __m128 sum = v_zero;

            for (int j = -1; j <= 1; ++j) {
                const T_in* row_ptr = src.ptr<T_in>(y + j);
                
                __m128 p_neg1, p_zero, p_pos1;

                if (std::is_same<T_in, uint8_t>::value) {
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(row_ptr);
                    p_neg1 = _mm_set_ps((float)p[x+2], (float)p[x+1], (float)p[x], (float)p[x-1]);
                    p_zero = _mm_set_ps((float)p[x+3], (float)p[x+2], (float)p[x+1], (float)p[x]);
                    p_pos1 = _mm_set_ps((float)p[x+4], (float)p[x+3], (float)p[x+2], (float)p[x+1]);
                } else { 
                    const float* p = reinterpret_cast<const float*>(row_ptr);
                    p_neg1 = _mm_loadu_ps(p + x - 1); 
                    p_zero = _mm_loadu_ps(p + x);
                    p_pos1 = _mm_loadu_ps(p + x + 1);
                }

                if (j == -1) {
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_neg1, k0)); 
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_zero, k1));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_pos1, k2));
                }
                else if (j == 0) {
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_neg1, k3));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_zero, k4));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_pos1, k5));
                }
                else { 
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_neg1, k6));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_zero, k7));
                    sum = _mm_add_ps(sum, _mm_mul_ps(p_pos1, k8));
                }
            }
            sum = _mm_div_ps(sum, v_norm); 
            _mm_storeu_ps(dst_ptr + x, sum); 
        }

        // Handle boundaries
        for (; x < stop_x_total; ++x) {
             dst_ptr[x] = convolve_3x3_serial(src, x, y, kernel, norm);
        }
    }
}

void gaussianHybrid(const cv::Mat& src_u8, cv::Mat& dst_f) {
    convolve_3x3_hybrid<uint8_t>(src_u8, dst_f, KERNEL_GAUSSIAN, GAUSSIAN_NORM);
}

void sobelXHybrid(const cv::Mat& src_f, cv::Mat& dst_f) {
    convolve_3x3_hybrid<float>(src_f, dst_f, KERNEL_SOBEL_X);
}

void sobelYHybrid(const cv::Mat& src_f, cv::Mat& dst_f) {
    convolve_3x3_hybrid<float>(src_f, dst_f, KERNEL_SOBEL_Y);
}

void magnitudeHybrid(const cv::Mat& edge_x_f, const cv::Mat& edge_y_f, cv::Mat& dst_u8) {
    CV_Assert(edge_x_f.type() == CV_32F && edge_y_f.type() == CV_32F && dst_u8.type() == CV_8U);
    const int width = edge_x_f.cols;
    const int height = edge_x_f.rows;
    const int stop_x_4 = (width / 4) * 4;
    
    const __m128 v_zero = _mm_setzero_ps(); 
    const __m128i v_zero_i = _mm_setzero_si128(); 
    const __m128 v_255 = _mm_set1_ps(255.0f);

    dst_u8.setTo(0);

    #pragma omp parallel for
    for (int y = 0; y < height; ++y) {
        const float* x_ptr = edge_x_f.ptr<float>(y);
        const float* y_ptr = edge_y_f.ptr<float>(y);
        uint8_t* dst_ptr = dst_u8.ptr<uint8_t>(y);

        int x = 0;
        for (; x < stop_x_4; x += 4) {
            __m128 v_ex = _mm_loadu_ps(x_ptr + x);
            __m128 v_ey = _mm_loadu_ps(y_ptr + x);
            
            __m128 v_ex2 = _mm_mul_ps(v_ex, v_ex);
            __m128 v_ey2 = _mm_mul_ps(v_ey, v_ey);
            
            __m128 v_sum_sq = _mm_add_ps(v_ex2, v_ey2);
            __m128 v_mag = _mm_sqrt_ps(v_sum_sq); 
            
            v_mag = _mm_max_ps(v_zero, v_mag); 
            v_mag = _mm_min_ps(v_255, v_mag); 
            
            __m128i v_mag_i = _mm_cvttps_epi32(v_mag); 
            __m128i v_mag_16 = _mm_packs_epi32(v_mag_i, v_zero_i);     
            __m128i v_mag_8 = _mm_packus_epi16(v_mag_16, v_zero_i); 
            
            *(int*)(dst_ptr + x) = _mm_cvtsi128_si32(v_mag_8); 
        }
        
        for (; x < width; ++x) {
            float ex = x_ptr[x];
            float ey = y_ptr[x];
            float mag = sqrtf(ex * ex + ey * ey);
            if (mag > 255.0f) mag = 255.0f;
            if (mag < 0.0f) mag = 0.0f; 
            dst_ptr[x] = (uint8_t)mag;
        }
    }
}


int main(int argc, char** argv) {
    std::string image_path = "../base.jpg";
    std::cout << "Loading image: " << image_path << std::endl;

    cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Error: Could not load image from " << image_path << std::endl;
        return -1;
    }

    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);

    // Holders for results
    cv::Mat blurred, edge_x, edge_y, magnitude_s, magnitude_p, magnitude_omp, magnitude_hyb;
    
    // Ensure size
    blurred.create(gray.size(), CV_32F);
    edge_x.create(gray.size(), CV_32F);
    edge_y.create(gray.size(), CV_32F);
    magnitude_s.create(gray.size(), CV_8U);
    magnitude_p.create(gray.size(), CV_8U);
    magnitude_omp.create(gray.size(), CV_8U);
    magnitude_hyb.create(gray.size(), CV_8U);

    std::cout << "Image size: " << gray.cols << "x" << gray.rows << std::endl;
    std::cout << "Threads Available: " << omp_get_max_threads() << std::endl;
    std::cout << "Running implementations 10 times for stable timing..." << std::endl << std::endl;

    // 1. SERIAL
    auto start_s = std::chrono::high_resolution_clock::now();
    for(int i=0; i<10; ++i) {
        gaussianSerial(gray, blurred);
        sobelXSerial(blurred, edge_x);
        sobelYSerial(blurred, edge_y);
        magnitudeSerial(edge_x, edge_y, magnitude_s);
    }
    auto end_s = std::chrono::high_resolution_clock::now();
    auto time_s = std::chrono::duration_cast<std::chrono::microseconds>(end_s - start_s).count() / 10;
    
    // 2. PARALLEL (SIMD ONLY)
    auto start_p = std::chrono::high_resolution_clock::now();
    for(int i=0; i<10; ++i) {
        gaussianParallel(gray, blurred);
        sobelXParallel(blurred, edge_x);
        sobelYParallel(blurred, edge_y);
        magnitudeParallel(edge_x, edge_y, magnitude_p);
    }
    auto end_p = std::chrono::high_resolution_clock::now();
    auto time_p = std::chrono::duration_cast<std::chrono::microseconds>(end_p - start_p).count() / 10;

    // 3. OPENMP ONLY
    auto start_omp = std::chrono::high_resolution_clock::now();
    for(int i=0; i<10; ++i) {
        gaussianOpenMP(gray, blurred);
        sobelXOpenMP(blurred, edge_x);
        sobelYOpenMP(blurred, edge_y);
        magnitudeOpenMP(edge_x, edge_y, magnitude_omp);
    }
    auto end_omp = std::chrono::high_resolution_clock::now();
    auto time_omp = std::chrono::duration_cast<std::chrono::microseconds>(end_omp - start_omp).count() / 10;

    // 4. HYBRID (OpenMP + SIMD)
    auto start_hyb = std::chrono::high_resolution_clock::now();
    for(int i=0; i<10; ++i) {
        gaussianHybrid(gray, blurred);
        sobelXHybrid(blurred, edge_x);
        sobelYHybrid(blurred, edge_y);
        magnitudeHybrid(edge_x, edge_y, magnitude_hyb);
    }
    auto end_hyb = std::chrono::high_resolution_clock::now();
    auto time_hyb = std::chrono::duration_cast<std::chrono::microseconds>(end_hyb - start_hyb).count() / 10;

    // REPORTING
    std::cout << "--- Execution Times ---" << std::endl;
    std::cout << "1. Serial: " << time_s << " us" << std::endl;
    std::cout << "2. SIMD (SSE3): " << time_p << " us" << std::endl;
    std::cout << "3. OpenMP: " << time_omp << " us" << std::endl;
    std::cout << "4. Hybrid (SIMD+OMP): " << time_hyb << " us" << std::endl;

    std::cout << std::endl << "--- Speedup (vs Serial) ---" << std::endl;
    printf("SIMD Speedup:   %.2fx\n", (double)time_s / time_p);
    printf("OpenMP Speedup: %.2fx\n", (double)time_s / time_omp);
    printf("Hybrid Speedup: %.2fx\n", (double)time_s / time_hyb);
    cv::Mat diff;
    double minVal, maxVal;

    std::cout << std::endl << "--- Verification (vs Serial) ---" << std::endl;

    // 1) SIMD vs Serial
    cv::absdiff(magnitude_s, magnitude_p, diff);
    cv::minMaxLoc(diff, &minVal, &maxVal);
    if (maxVal > 0) {
        std::cout << "SIMD vs Serial: WARNING, results differ! Max difference: "
                  << maxVal << std::endl;
    } else {
        std::cout << "SIMD vs Serial: SUCCESS, results are identical." << std::endl;
    }

    // 2) OpenMP vs Serial
    cv::absdiff(magnitude_s, magnitude_omp, diff);
    cv::minMaxLoc(diff, &minVal, &maxVal);
    if (maxVal > 0) {
        std::cout << "OpenMP vs Serial: WARNING, results differ! Max difference: "
                  << maxVal << std::endl;
    } else {
        std::cout << "OpenMP vs Serial: SUCCESS, results are identical." << std::endl;
    }

    // 3) Hybrid vs Serial
    cv::absdiff(magnitude_s, magnitude_hyb, diff);
    cv::minMaxLoc(diff, &minVal, &maxVal);
    if (maxVal > 0) {
        std::cout << "Hybrid vs Serial: WARNING, results differ! Max difference: "
                  << maxVal << std::endl;
    } else {
        std::cout << "Hybrid vs Serial: SUCCESS, results are identical." << std::endl;
    }
    // VERIFICATION
   /* cv::Mat diff;
    // Verify Hybrid against Serial
    cv::absdiff(magnitude_s, magnitude_hyb, diff);
    double minVal, maxVal;
    cv::minMaxLoc(diff, &minVal, &maxVal);
    
    std::cout << std::endl << "--- Verification (Hybrid vs Serial) ---" << std::endl;
    if (maxVal > 0) {
        std::cout << "WARNING: Results differ! Max difference: " << maxVal << std::endl;
    } else {
        std::cout << "SUCCESS: Results are identical." << std::endl;
    }*/

    std::cout << "\nSaving results to disk..." << std::endl;
    cv::imwrite("../magnitude_serial.jpg", magnitude_s);
    cv::imwrite("../magnitude_parallel.jpg", magnitude_p);
    cv::imwrite("../magnitude_openmp.jpg", magnitude_omp);
    cv::imwrite("../magnitude_hybrid.jpg", magnitude_hyb);
    
    return 0;
}