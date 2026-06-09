#include <opencv2/opencv.hpp>
#include <iostream>
#include <immintrin.h> 
#include <chrono>
#include <smmintrin.h>
#include "omp.h"
using namespace cv;
using namespace std;

float __a(int x, int y, int h, int w) {
    return float(x + y) / float(h + w);
}


uchar __out(uchar waterMark, uchar base, float a) {
    float result = a * waterMark + (1 - a) * base;
    return (uchar)saturate_cast<uchar>(result);
}
void serial(const uchar* basePtr,    
    const uchar* wmPtr,         
    uchar* outPtr,               
    int rows,                    
    int cols,                    
    int channels,int step ) {
        int idx;
        for (int i=0 ; i< rows ; i++)
            for (int j=0 ; j < cols ; j++) {
                idx = i * step + j * channels;
                outPtr[idx]     = __out(wmPtr[idx], basePtr[idx], __a(j, i, cols, rows));
                outPtr[idx + 1] = __out(wmPtr[idx + 1], basePtr[idx + 1], __a(j, i, cols, rows));
                outPtr[idx + 2] = __out(wmPtr[idx + 2], basePtr[idx + 2], __a(j, i, cols, rows));
            } 
    }

void serialOpenMP(const uchar* basePtr,    
    const uchar* wmPtr,         
    uchar* outPtr,               
    int rows,                    
    int cols,                    
    int channels,int step ) {
        int idx;
        #pragma omp parallel for num_threads(8) schedule(static) private(idx)
        for (int i=0 ; i< rows ; i++)
            for (int j=0 ; j < cols ; j++) {
                idx = i * step + j * channels;
                outPtr[idx]     = __out(wmPtr[idx], basePtr[idx], __a(j, i, cols, rows));
                outPtr[idx + 1] = __out(wmPtr[idx + 1], basePtr[idx + 1], __a(j, i, cols, rows));
                outPtr[idx + 2] = __out(wmPtr[idx + 2], basePtr[idx + 2], __a(j, i, cols, rows));
            } 
    }
void parallel(const uchar* basePtr, const uchar* wmPtr, uchar* outPtrParallel,
        int row, int cols, int step, int channels,
        __m128 mc1, __m128 mc2, __m128 mc3, __m128 mc4,
        __m128i &m1, __m128i &m2, __m128i &low4_1, __m128i &low4_2, __m128i &outI, __m128i &out8,
        __m128 &ma, __m128 &low4f_1, __m128 &low4f_2,__m128 &mTmpI,__m128 &mTmpN,
        float &a) {
    int idx;
    for (int i=0 ; i< row ; i++)
        for (int j=0 ; j < cols ; j+=4) {
            idx = i * step + j * channels;
            a = __a(j, i, cols, row);
                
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
}
void parallelOpenMP(const uchar* basePtr, const uchar* wmPtr, uchar* outPtrParallel,
    int row, int cols, int step, int channels,
    __m128 mc1, __m128 mc2, __m128 mc3, __m128 mc4,
    __m128i &m1, __m128i &m2, __m128i &low4_1, __m128i &low4_2, __m128i &outI, __m128i &out8,
    __m128 &ma, __m128 &low4f_1, __m128 &low4f_2,__m128 &mTmpI,__m128 &mTmpN,
    float &a) {
        int idx;
    #pragma omp parallel for num_threads(8) schedule(static) private(idx,m1,m2,low4_1,low4_2,outI,out8,ma,low4f_1,low4f_2,mTmpI,mTmpN,a)
    for (int i=0 ; i< row ; i++)
        for (int j=0 ; j < cols ; j+=4) {
            idx = i * step + j * channels;
            a = __a(j, i, cols, row);
            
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
}
int main() {
    //loading inputs
    Mat waterMark = imread("watermark.png");
    Mat base = imread("base.jpg");

    resize(waterMark, waterMark, base.size(), 0, 0, INTER_LINEAR);

    int i,j,idx;
    Mat outImageSerial(base.size(), base.type());
    Mat outImageParallel(base.size(), base.type());
    Mat outImageSerialOpenMP(base.size(), base.type());
    Mat outImageParallelOpenMP(base.size(), base.type());
    uchar* basePtr = base.data;
    uchar* wmPtr   = waterMark.data;
    uchar* outPtrSerial  = outImageSerial.data;
    uchar* outPtrParallel  = outImageParallel.data;
    uchar* outPtrSerialOpenMP  = outImageSerialOpenMP.data;
    uchar* outPtrParallelOpenMP  = outImageParallelOpenMP.data;
    //Serial
    auto start = chrono::high_resolution_clock::now();
    serial(basePtr,wmPtr,outPtrSerial,base.rows,base.cols,base.channels(), base.step );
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
    parallel(basePtr,wmPtr, outPtrParallel,base.rows, base.cols, base.step,base.channels(),
        mc1, mc2,  mc3,  mc4,
         m1,  m2,  low4_1,  low4_2,  outI,  out8,
         ma,  low4f_1,  low4f_2, mTmpI, mTmpN
         ,a);
        
    auto end = chrono::high_resolution_clock::now();
    //Serial OpenMP 
    serialOpenMP(basePtr,wmPtr,outPtrSerialOpenMP,base.rows,base.cols,base.channels(), base.step );
    auto middle1 = chrono::high_resolution_clock::now();
    //Parallel OpenMP
    denom = static_cast<float>(base.cols + base.rows);
    mc1 = _mm_set_ps(1.0f/denom, 0.0f, 0.0f, 0.0f);
    mc2 = _mm_setr_ps(1.0f/denom, 1.0f/denom, 2.0f/denom, 2.0f/denom);
    mc3 = _mm_setr_ps(2.0f/denom, 3.0f/denom, 3.0f/denom, 3.0f/denom);
    mc4 = _mm_set1_ps(1.0f);
    parallelOpenMP(basePtr,wmPtr, outPtrParallelOpenMP,base.rows, base.cols, base.step,base.channels(),
        mc1, mc2,  mc3,  mc4,
         m1,  m2,  low4_1,  low4_2,  outI,  out8,
         ma,  low4f_1,  low4f_2, mTmpI, mTmpN
         ,a);
    auto middle2 = chrono::high_resolution_clock::now();
    //output check
    //imshow("Parallel OMP Image", outImageParallelOpenMP);
    //waitKey(0);
    //imshow("Serial OMP Image", outImageSerialOpenMP);
    //waitKey(0);
    //imshow("Parallel Image", outImageParallel);
    //waitKey(0);
    //imshow("Serial Image", outImageSerial);
    //waitKey(0);

    chrono::duration<double> serialTime = middle - start;
    chrono::duration<double> parallelTime = end - middle;
    chrono::duration<double> serialTimeOpenMP = middle1 - end;
    chrono::duration<double> parallelTimeOpenMP = middle2 - middle1;
    double seconds = serialTime.count();

    double cpuGHz = 2.3; 
    double cycles = seconds * cpuGHz * 1e9;
    cout << "Time Serial: " << seconds << " s\n";
    cout << "Estimated CPU cycles Serial: " << cycles << endl;
    seconds = parallelTime.count();
    double cycles2 = seconds * cpuGHz * 1e9;
    cout << "Time Parallel: " << seconds << " s\n";
    cout << "Estimated CPU cycles Parallel: " << cycles2 << endl;
    cout << "Speed-up Parallel: " << float(cycles)/float(cycles2) << endl;
    seconds = serialTimeOpenMP.count();
    double cycles3 = seconds * cpuGHz * 1e9;
    cout << "Time serial openmp: " << seconds << " s\n";
    cout << "Estimated CPU cycles Serial openmp: " << cycles3 << endl;
    cout << "Speed-up OpenMP serial: " << float(cycles)/float(cycles3) << endl;
    seconds = parallelTimeOpenMP.count();
    double cycles4 = seconds * cpuGHz * 1e9;
    cout << "Time parallel openmp: " << seconds << " s\n";
    cout << "Estimated CPU cycles parallel openmp: " << cycles4 << endl;
    cout << "Speed-up Hybrid: " << float(cycles)/float(cycles4) << endl;
    return 0;
}
