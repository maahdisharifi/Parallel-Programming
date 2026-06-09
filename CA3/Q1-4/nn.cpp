#include <iostream>
#include <immintrin.h> 
#include <chrono>
#include <vector>
#include <smmintrin.h>
#include <cstdlib>
#include "omp.h"
using namespace std;

vector<int> generateRandomInputs(int n, int minVal = -3, int maxVal = 3) {
    vector<int> inputs(n);
    for (int i = 0; i < n; ++i)
        inputs[i] = rand() % (maxVal - minVal + 1) + minVal;
    return inputs;
}

int node (vector<int> inputs,vector<int> weights, int bias) {
    int sum = 0;
    for (size_t i = 0; i < inputs.size(); ++i)
        sum += inputs[i] * weights[i];
    sum += bias;

    return (sum > 0) ? sum : 0;
}
int nodeParallel (vector<int>& inputs,vector<int>& weights, __m128i bias,__m128i mi,__m128i mw,__m128i mo,__m128i acc) {
   
    for ( size_t i = 0; i < inputs.size(); i += 4) {
        mi = _mm_loadu_si128((__m128i*)&inputs[i]);
        mw = _mm_loadu_si128((__m128i*)&weights[i]);

        mo = _mm_mullo_epi32(mi, mw);
        acc = _mm_add_epi32(acc, mo);
    }
    acc = _mm_hadd_epi32(acc, acc);
    acc = _mm_hadd_epi32(acc, acc);
    acc = _mm_add_epi32(acc, bias);
    int sum = _mm_cvtsi128_si32(acc);

    return (sum > 0) ? sum : 0;
}
vector<vector<int>> transpose(const vector<vector<int>>& mat) {
    if (mat.empty()) return {};
    size_t rows = mat.size();
    size_t cols = mat[0].size();
    vector<vector<int>> trans(cols, vector<int>(rows));
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            trans[j][i] = mat[i][j];
    return trans;
}
void serial(
     vector<int>& inputs,
     vector<vector<int>>&  weights_layer0,
     vector<vector<int>>&  weights_layer1,
     vector<vector<int>>&  weights_layer2,
     vector<int>&  bias,
    int n,
    vector<int>&  outputs_layer0S,
    vector<int>&  outputs_layer1S,
    vector<int>&  outputs_layer2S
) {
    for (int i = 0; i < n; ++i) {
        outputs_layer0S[i] = node(inputs, weights_layer0[i], bias[0]);
    }
    for (int i = 0; i < 2 * n; ++i) {
        outputs_layer1S[i] = node(outputs_layer0S, weights_layer1[i], bias[1]);
    }
    for (int i = 0; i < n; ++i) {
        outputs_layer2S[i] = node(outputs_layer1S, weights_layer2[i], bias[2]);
    }
}
void parallel(
     vector<int>& inputs,
     vector<vector<int>>& weights_layer0,
     vector<vector<int>>& weights_layer1,
     vector<vector<int>>& weights_layer2,
     vector<int>& bias,
    int n,
    vector<int>& outputs_layer0P,
    vector<int>& outputs_layer1P,
    vector<int>& outputs_layer2P
) {
    __m128i mi, mw, mo, acc, mbias0, mbias1, mbias2;

    mbias0 = _mm_set1_epi32(bias[0]);
    mbias1 = _mm_set1_epi32(bias[1]);
    mbias2 = _mm_set1_epi32(bias[2]);

    acc = _mm_setzero_si128();
    for (int i = 0; i < n; ++i) {
        outputs_layer0P[i] = nodeParallel(inputs, weights_layer0[i], mbias0, mi, mw, mo, acc);
    }

    acc = _mm_setzero_si128();
    for (int i = 0; i < 2 * n; ++i) {
        outputs_layer1P[i] = nodeParallel(outputs_layer0P, weights_layer1[i], mbias1, mi, mw, mo, acc);
    }

    acc = _mm_setzero_si128();
    for (int i = 0; i < n; ++i) {
        outputs_layer2P[i] = nodeParallel(outputs_layer1P, weights_layer2[i], mbias2, mi, mw, mo, acc);
    }
}
void serialOpenMP(
    vector<int>& inputs,
    vector<vector<int>>&  weights_layer0,
    vector<vector<int>>&  weights_layer1,
    vector<vector<int>>&  weights_layer2,
    vector<int>&  bias,
   int n,
   vector<int>&  outputs_layer0S,
   vector<int>&  outputs_layer1S,
   vector<int>&  outputs_layer2S
) {
    #pragma omp parallel for num_threads(4) schedule(dynamic)
    for (int i = 0; i < n; ++i) {
        outputs_layer0S[i] = node(inputs, weights_layer0[i], bias[0]);
    }
    #pragma omp parallel for num_threads(4) schedule(dynamic)
    for (int i = 0; i < 2 * n; ++i) {
        outputs_layer1S[i] = node(outputs_layer0S, weights_layer1[i], bias[1]);
    }
    #pragma omp parallel for num_threads(4) schedule(dynamic)
    for (int i = 0; i < n; ++i) {
        outputs_layer2S[i] = node(outputs_layer1S, weights_layer2[i], bias[2]);
    }
}
void parallelOpenMP(
    vector<int>& inputs,
    vector<vector<int>>& weights_layer0,
    vector<vector<int>>& weights_layer1,
    vector<vector<int>>& weights_layer2,
    vector<int>& bias,
   int n,
   vector<int>& outputs_layer0P,
   vector<int>& outputs_layer1P,
   vector<int>& outputs_layer2P
) {
   __m128i mi, mw, mo, acc, mbias0, mbias1, mbias2;

   mbias0 = _mm_set1_epi32(bias[0]);
   mbias1 = _mm_set1_epi32(bias[1]);
   mbias2 = _mm_set1_epi32(bias[2]);

   acc = _mm_setzero_si128();
   #pragma omp parallel for num_threads(4) schedule(static)
   for (int i = 0; i < n; ++i) {
       outputs_layer0P[i] = nodeParallel(inputs, weights_layer0[i], mbias0, mi, mw, mo, acc);
   }

   acc = _mm_setzero_si128();
   #pragma omp parallel for num_threads(4) schedule(static)
   for (int i = 0; i < 2 * n; ++i) {
       outputs_layer1P[i] = nodeParallel(outputs_layer0P, weights_layer1[i], mbias1, mi, mw, mo, acc);
   }

   acc = _mm_setzero_si128();
   #pragma omp parallel for num_threads(4) schedule(static)
   for (int i = 0; i < n; ++i) {
       outputs_layer2P[i] = nodeParallel(outputs_layer1P, weights_layer2[i], mbias2, mi, mw, mo, acc);
   }
}
int main() {
    //initialize
    int n = 4096;
    srand(time(0)); 
    vector<int> inputs = generateRandomInputs(n);
    vector<vector<int>> weights_layer0;
    vector<vector<int>> weights_layer1;
    vector<vector<int>> weights_layer2;
    vector<int> outputs_layer0S;
    vector<int> outputs_layer1S;
    vector<int> outputs_layer2S;
    vector<int> outputs_layer0Somp;
    vector<int> outputs_layer1Somp;
    vector<int> outputs_layer2Somp;
    vector<int> outputs_layer0P;
    vector<int> outputs_layer1P;
    vector<int> outputs_layer2P;
    vector<int> outputs_layer0Pomp;
    vector<int> outputs_layer1Pomp;
    vector<int> outputs_layer2Pomp;
    outputs_layer0S.resize(n);
    outputs_layer1S.resize(2*n);
    outputs_layer2S.resize(n);
    outputs_layer0P.resize(n);
    outputs_layer1P.resize(2*n);
    outputs_layer2P.resize(n);
    outputs_layer0Somp.resize(n);
    outputs_layer1Somp.resize(2*n);
    outputs_layer2Somp.resize(n);
    outputs_layer0Pomp.resize(n);
    outputs_layer1Pomp.resize(2*n);
    outputs_layer2Pomp.resize(n);
    vector<int> bias = generateRandomInputs(3);
    for (int i =0; i <inputs.size();++i) {
        vector<int> temp = generateRandomInputs(n);
        weights_layer0.push_back(temp);
    }
    for (int i =0; i <n;++i) {
        vector<int> temp = generateRandomInputs(2*n);
        weights_layer1.push_back(temp);
    }
    for (int i =0; i <2*n;++i) {
        vector<int> temp = generateRandomInputs(n);
        weights_layer2.push_back(temp);
    }
    weights_layer0 = transpose(weights_layer0);
    weights_layer1 = transpose(weights_layer1);
    weights_layer2 = transpose(weights_layer2);
    //serial
    auto start = chrono::high_resolution_clock::now();
    serial( inputs,weights_layer0,weights_layer1,weights_layer2,bias,n,outputs_layer0S,outputs_layer1S,outputs_layer2S);

    
    //parallel
    auto middle = chrono::high_resolution_clock::now();
    parallel(inputs,weights_layer0,weights_layer1,weights_layer2,bias,n,outputs_layer0P,outputs_layer1P,outputs_layer2P);

    auto middle1 = chrono::high_resolution_clock::now();
    //serial omp
    serialOpenMP( inputs,weights_layer0,weights_layer1,weights_layer2,bias,n,outputs_layer0Somp,outputs_layer1Somp,outputs_layer2Somp);

    
    //parallel omp
    auto middle4 = chrono::high_resolution_clock::now();
    
    parallelOpenMP(inputs,weights_layer0,weights_layer1,weights_layer2,bias,n,outputs_layer0Pomp,outputs_layer1Pomp,outputs_layer2Pomp);

    auto middle5 = chrono::high_resolution_clock::now();
    //output check
    int sumSerial = 0;
    for (int i =0; i < n; ++i) {
        sumSerial += outputs_layer2S[i];
    }
    int sumParallel = 0;
    for (int i =0; i < n; ++i) {
        sumParallel += outputs_layer2P[i];
    }
    int sumSerialOpenMP = 0;
    for (int i =0; i < n; ++i) {
        sumSerialOpenMP += outputs_layer2Somp[i];
    }
    int sumParallelOpenMP = 0;
    for (int i =0; i < n; ++i) {
        sumParallelOpenMP += outputs_layer2Pomp[i];
    }
    cout << "Sum Outputs Serial: " << sumSerial << endl;
    cout << "Sum Outputs Parallel: " << sumParallel << endl;
    cout << "Sum Outputs Serial OpenMP: " << sumSerialOpenMP << endl;
    cout << "Sum Outputs Parallel OpenMP: " << sumParallelOpenMP << endl;
    
    chrono::duration<double> serialTime = middle - start;
    chrono::duration<double> parallelTime = middle1 - middle;
    chrono::duration<double> serialTimeOmp = middle4 - middle1;
    chrono::duration<double> ParallelTimeOmp = middle5 - middle4;
    double seconds = serialTime.count();
    double cpuGHz = 2.3; 
    double cycles = seconds * cpuGHz * 1e9;
    cout << "Time Serial: " << seconds << " s\n";
    cout << "Estimated CPU cycles Serial: " << cycles << endl;
    seconds = parallelTime.count();
    double cycles2 = seconds * cpuGHz * 1e9;
    cout << "Time Parallel: " << seconds << " s\n";
    cout << "Estimated CPU cycles Parallel: " << cycles2 << endl;
    seconds = serialTimeOmp.count();
    double cycles3 = seconds * cpuGHz * 1e9;
    cout << "Time Serial Omp: " << seconds << " s\n";
    cout << "Estimated CPU cycles Serial Omp: " << cycles3 << endl;
    seconds = ParallelTimeOmp.count();
    double cycles4 = seconds * cpuGHz * 1e9;
    cout << "Time Hybrid: " << seconds << " s\n";
    cout << "Estimated CPU cycles Hybrid: " << cycles4 << endl;
    cout << "Speed-up Parallel: " << float(cycles)/float(cycles2) << endl;    
    cout << "Speed-up Omp: " << float(cycles)/float(cycles3) << endl;     
    cout << "Speed-up Hybrid: " << float(cycles)/float(cycles4) << endl; 
    return 0;
}