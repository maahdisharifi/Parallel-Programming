#include <opencv2/opencv.hpp>
#include <iostream>
#include <immintrin.h> 
#include <chrono>
#include <smmintrin.h>
using namespace cv;
using namespace std;

float __a(int x, int y, int h, int w) {
    return float(x + y) / float(h + w);
}


uchar __out(uchar waterMark, uchar base, float a) {
    float result = a * waterMark + (1 - a) * base;
    return (uchar)saturate_cast<uchar>(result);
}

int main() {
    //loading inputs
    Mat waterMark = imread("watermark.png");
    Mat base = imread("base.jpg");

    resize(waterMark, waterMark, base.size(), 0, 0, INTER_LINEAR);

    int i,j,idx;
    Mat outImageSerial(base.size(), base.type());
    Mat outImageParallel(base.size(), base.type());
    uchar* basePtr = base.data;
    uchar* wmPtr   = waterMark.data;
    uchar* outPtrSerial  = outImageSerial.data;
    uchar* outPtrParallel  = outImageParallel.data;
    //Serial
    auto start = chrono::high_resolution_clock::now();
    for (i=0 ; i< base.rows ; i++)
        for (j=0 ; j < base.cols ; j++) {
            idx = i * base.step + j * base.channels();
            outPtrSerial[idx]     = __out(wmPtr[idx], basePtr[idx], __a(j, i, base.cols, base.rows));
            outPtrSerial[idx + 1] = __out(wmPtr[idx + 1], basePtr[idx + 1], __a(j, i, base.cols, base.rows));
            outPtrSerial[idx + 2] = __out(wmPtr[idx + 2], basePtr[idx + 2], __a(j, i, base.cols, base.rows));
        } 

    auto middle = chrono::high_resolution_clock::now();
    //Parallel 
    __m128i m1,m2,m3,low4_1,low4_2,outI;
    __m128i out8;
    __m128 ma,low4f_1,low4f_2;
    float denom = static_cast<float>(base.cols + base.rows);
    __m128 mc1 = _mm_set_ps(1.0f/denom, 0.0f, 0.0f, 0.0f);
    __m128 mc2 = _mm_setr_ps(1.0f/denom, 1.0f/denom, 2.0f/denom, 2.0f/denom);
    __m128 mc3 = _mm_setr_ps(2.0f/denom, 3.0f/denom, 3.0f/denom, 3.0f/denom);
    __m128 mc4 = _mm_set1_ps(1.0f);
    __m128 mTmpI,mTmpN;

    float a;
    for (i=0 ; i< base.rows ; i++)
        for (j=0 ; j < base.cols ; j+=4) {
            idx = i * base.step + j * base.channels();
            a = __a(j, i, base.cols, base.rows);
            
            ma =  _mm_set1_ps(a);  
            mTmpI = _mm_add_ps(ma,mc1);
            mTmpN = _mm_sub_ps(mc4,mTmpI);
            
            m1 = _mm_loadu_si128((__m128i*)(wmPtr + idx));
            
            low4_1 = _mm_cvtepu8_epi32(m1);
            low4f_1 = _mm_cvtepi32_ps(low4_1);
            low4f_1 = _mm_mul_ps(low4f_1,mTmpI);
            
            m2 = _mm_loadu_si128((__m128i*)(basePtr + idx));
            
            low4_2 = _mm_cvtepu8_epi32(m2);
            low4f_2 = _mm_cvtepi32_ps(low4_2);
            low4f_2 = _mm_mul_ps(low4f_2,mTmpN);
            
            low4f_1 = _mm_add_ps(low4f_1,low4f_2);
            outI = _mm_cvtps_epi32(low4f_1);
            
            out8 = _mm_packus_epi16(_mm_packs_epi32(outI, _mm_setzero_si128()), _mm_setzero_si128());
            
            _mm_storeu_si32(outPtrParallel + idx, out8);
            
                //
            mTmpI = _mm_add_ps(ma,mc2);
            mTmpN = _mm_sub_ps(mc4,mTmpI);

            m1 = _mm_loadu_si128((__m128i*)(wmPtr + idx + 4));
            low4_1 = _mm_cvtepu8_epi32(m1);
            low4f_1 = _mm_cvtepi32_ps(low4_1);
            low4f_1 = _mm_mul_ps(low4f_1,mTmpI);

            m2 = _mm_loadu_si128((__m128i*)(basePtr + idx  + 4));
            low4_2 = _mm_cvtepu8_epi32(m2);
            low4f_2 = _mm_cvtepi32_ps(low4_2);
            low4f_2 = _mm_mul_ps(low4f_2,mTmpN);

            low4f_1 = _mm_add_ps(low4f_1,low4f_2);
            outI = _mm_cvtps_epi32(low4f_1);
            out8 = _mm_packus_epi16(_mm_packs_epi32(outI, _mm_setzero_si128()), _mm_setzero_si128());
            _mm_storeu_si32(outPtrParallel + idx + 4, out8);
            
            //
            mTmpI = _mm_add_ps(ma,mc3);
            mTmpN = _mm_sub_ps(mc4,mTmpI);

            m1 = _mm_loadu_si128((__m128i*)(wmPtr + idx + 8));
            low4_1 = _mm_cvtepu8_epi32(m1);
            low4f_1 = _mm_cvtepi32_ps(low4_1);
            low4f_1 = _mm_mul_ps(low4f_1,mTmpI);

            m2 = _mm_loadu_si128((__m128i*)(basePtr + idx  + 8));
            low4_2 = _mm_cvtepu8_epi32(m2);
            low4f_2 = _mm_cvtepi32_ps(low4_2);
            low4f_2 = _mm_mul_ps(low4f_2,mTmpN);

            low4f_1 = _mm_add_ps(low4f_1,low4f_2);
            outI = _mm_cvtps_epi32(low4f_1);
            out8 = _mm_packus_epi16(_mm_packs_epi32(outI, _mm_setzero_si128()), _mm_setzero_si128());
            _mm_storeu_si32(outPtrParallel + idx + 8, out8);

        }
        
    auto end = chrono::high_resolution_clock::now();

    
    //output check

    imshow("Parallel Image", outImageParallel);
    waitKey(0);
    imshow("Serial Image", outImageSerial);
    waitKey(0);

    chrono::duration<double> serialTime = middle - start;
    chrono::duration<double> parallelTime = end - middle;
    
    double seconds = serialTime.count();

    double cpuGHz = 2.3; 
    double cycles = seconds * cpuGHz * 1e9;
    cout << "Time Serial: " << seconds << " s\n";
    cout << "Estimated CPU cycles Serial: " << cycles << endl;
    seconds = parallelTime.count();
    double cycles2 = seconds * cpuGHz * 1e9;
    cout << "Time Parallel: " << seconds << " s\n";
    cout << "Estimated CPU cycles Parallel: " << cycles2 << endl;
    cout << "Speed-up: " << float(cycles)/float(cycles2) << endl;

    return 0;
}
