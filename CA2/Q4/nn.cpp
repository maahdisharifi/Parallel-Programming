#include <iostream>
#include <immintrin.h> 
#include <chrono>
#include <vector>
#include <smmintrin.h>
#include <cstdlib>
#include <ctime>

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
int nodeParallel (vector<int> inputs,vector<int> weights, __m128i bias,__m128i mi,__m128i mw,__m128i mo,__m128i acc) {
   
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

int main() {
    //initialize
    srand(time(0)); 
    vector<int> inputs = generateRandomInputs(8);
    vector<vector<int>> weights_layer0;
    vector<vector<int>> weights_layer1;
    vector<vector<int>> weights_layer2;
    vector<int> outputs_layer0S;
    vector<int> outputs_layer1S;
    vector<int> outputs_layer2S;
    vector<int> outputs_layer0P;
    vector<int> outputs_layer1P;
    vector<int> outputs_layer2P;
    vector<int> bias = generateRandomInputs(3);
    for (int i =0; i <inputs.size();++i) {
        vector<int> temp = generateRandomInputs(8);
        weights_layer0.push_back(temp);
    }
    for (int i =0; i <8;++i) {
        vector<int> temp = generateRandomInputs(16);
        weights_layer1.push_back(temp);
    }
    for (int i =0; i <16;++i) {
        vector<int> temp = generateRandomInputs(8);
        weights_layer2.push_back(temp);
    }
    weights_layer0 = transpose(weights_layer0);
    weights_layer1 = transpose(weights_layer1);
    weights_layer2 = transpose(weights_layer2);
    //serial
    auto start = chrono::high_resolution_clock::now();
    for (int i = 0; i < 8; ++i) {
        outputs_layer0S.push_back(node(inputs,weights_layer0[i],bias[0]));
    }
    for (int i = 0; i < 16; ++i) {
        outputs_layer1S.push_back(node(outputs_layer0S,weights_layer1[i],bias[1]));
    }
    for (int i = 0; i < 8; ++i) {
        outputs_layer2S.push_back(node(outputs_layer1S,weights_layer2[i],bias[2]));
    }
    //parallel
    auto middle = chrono::high_resolution_clock::now();
    __m128i mi,mw,mo,acc,mbias0,mbias1,mbias2;
    mbias0 = _mm_set1_epi32(bias[0]);
    mbias1 = _mm_set1_epi32(bias[1]);
    mbias2 = _mm_set1_epi32(bias[2]);
    acc = _mm_setzero_si128();
    for (int i = 0; i < 8; ++i) {
        outputs_layer0P.push_back(nodeParallel(inputs,weights_layer0[i],mbias0,mi,mw,mo,acc));
    }
    acc = _mm_setzero_si128();
    for (int i = 0; i < 16; ++i) {
        outputs_layer1P.push_back(nodeParallel(outputs_layer0P,weights_layer1[i],mbias1,mi,mw,mo,acc));
    }
    acc = _mm_setzero_si128();
    for (int i = 0; i < 8; ++i) {
        outputs_layer2P.push_back(nodeParallel(outputs_layer1P,weights_layer2[i],mbias2,mi,mw,mo,acc));
    }
    auto end = chrono::high_resolution_clock::now();
    chrono::duration<double> serialTime = middle - start;
    chrono::duration<double> parallelTime = end - middle;
    
    //output check
    for (int i = 0; i < 8; ++i) {
        cout << "output serial Node " << i << ": " << outputs_layer2S[i] << " output parallel Node " << i << ": " << outputs_layer2P[i] << endl;
    }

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