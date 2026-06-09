#include <iostream>
#include <cuda_runtime.h>

#define N 16
using namespace std;
__global__ void bitonicSortStep(int* dev_values, int j, int k)
{
    unsigned int i = threadIdx.x;
    unsigned int ixj = i ^ j;

    if (ixj > i)
    {
        if ((i & k) == 0)
        {
            if (dev_values[i] > dev_values[ixj])
            {
                int temp = dev_values[i];
                dev_values[i] = dev_values[ixj];
                dev_values[ixj] = temp;
            }
        }
        else
        {
            if (dev_values[i] < dev_values[ixj])
            {
                int temp = dev_values[i];
                dev_values[i] = dev_values[ixj];
                dev_values[ixj] = temp;
            }
        }
    }
}

int main()
{
    int h_values[N] = {5, 7, 6, 8, 2, 4, 11, 9, 3, 12, 1, 14, 10, 15, 13, 16};
    int* d_values = nullptr;
    cout << "Input array:\n";
    for (int i = 0; i < N; i++)
        cout << h_values[i] << " ";
    cout << endl;
    cudaMalloc(&d_values, N * sizeof(int));
    cudaMemcpy(d_values, h_values, N * sizeof(int), cudaMemcpyHostToDevice);

    dim3 blocks(1);
    dim3 threads(N);

    for (int k = 2; k <= N; k <<= 1)
    {
        for (int j = k >> 1; j > 0; j >>= 1)
        {
            bitonicSortStep<<<blocks, threads>>>(d_values, j, k);
            cudaDeviceSynchronize();
        }
    }

    cudaMemcpy(h_values, d_values, N * sizeof(int), cudaMemcpyDeviceToHost);

    cout << "Sorted array:\n";
    for (int i = 0; i < N; i++)
        cout << h_values[i] << " ";
    cout << endl;

    cudaFree(d_values);
    return 0;
}
