# Parallel Programming

This repository contains a collection of computer assignments completed for the **Parallel Programming** course. The projects demonstrate the application of various parallel computing architectures, ranging from Data-Level Parallelism (SIMD) to Thread-Level Parallelism (OpenMP, Pthreads) and GPU Programming (CUDA). 

The primary objective of these implementations is to optimize serial algorithms, achieve significant execution speedups, and evaluate performance bottlenecks across different hardware configurations.

## 🛠️ Technologies & Tools
- **Languages**: C, C++
- **Parallel Paradigms**: SIMD (Intel Intrinsics), OpenMP, POSIX Threads (Pthreads), CUDA
- **Libraries/Tools**: OpenCV, CMake, Intel Parallel Studio (Inspector)

---

## 🚀 Projects Overview

### [CA1: CPU Information & SIMD Basics](./CA1)
- Extracted processor specifications (generation, model, base frequency, physical/virtual core count, cache size, and supported SIMD architectures) using the `cpuid` instruction.
- Explored Hyperthreading impacts and implemented a C/C++ utility function to parse and print 128-bit vector registers (`__mm128i`) in various signed/unsigned formats.

### [CA2: Data-Level Parallelism (SIMD)](./CA2)
Accelerated common algorithms exclusively using SIMD vectorization:
- **Statistical Analysis**: Calculated the variance of a massive numeric dataset.
- **Image Processing**: Blended a gradient-transparency watermark onto a base image using OpenCV.
- **Computer Vision**: Implemented the Sobel edge detection filter using parallel 2D convolution.
- **Deep Learning**: Programmed the forward pass of a 3-layer Fully Connected Neural Network (FCNN), parallelizing the weighted sum and activation functions.

### [CA3: Thread-Level Parallelism (OpenMP)](./CA3)
- **Hybrid Parallelization**: Refactored the image processing and mathematical algorithms from CA2 using OpenMP and combined **OpenMP + SIMD** approaches to evaluate multi-core scaling.
- **Fractal Generation**: Parallelized the computation and visualization of the Multi-Julia Set in the complex plane, rendering the divergence patterns over 1,000 iterations to evaluate load balancing.

### [CA4: Real-Time Pipeline (Pthreads)](./CA4)
- Developed a real-time, multi-stage video processing pipeline using POSIX Threads.
- **Architecture**: 
  - *Input Thread*: Captures frames from a live webcam feed.
  - *Processing Thread(s)*: Converts frames to grayscale and applies Sobel edge detection concurrently.
  - *Output Thread*: Reconstructs the video stream to a file and computes average FPS.
- Designed custom **Thread-Safe Queues** with blocking mechanisms, mutually exclusive access, and graceful shutdown protocols for safe inter-thread communication.

### [CA5: Profiling & Debugging (Intel Tools)](./CA5)
- **Algorithm Optimization**: Parallelized a backtracking pathfinding algorithm for a maze solver based on the 4-step parallelization methodology (Decomposition, Assignment, Orchestration, Mapping).
- **Memory Debugging**: Utilized **Intel Inspector** to analyze, document, and resolve critical memory issues (memory leaks, use-after-free, uninitialized memory, and buffer overflows) in legacy C code.

### [CA6: GPU Computing (CUDA)](./CA6)
- **Template Matching**: Implemented a highly parallelized 2D Template Matching kernel on the GPU to locate a template within a larger image using Global, Constant, and Shared memory optimizations.
- **Bitonic Sort**: Designed a CUDA-based Bitonic Sort algorithm to efficiently sort data arrays exploiting GPU thread hierarchy in $O(N \log^2(N))$ time.

---

## 📂 Repository Structure

```text
Parallel-Programming/
├── CA1
│   ├── CA#01.pdf
│   ├── Q1.cpp
│   ├── Q2.c
│   └── report.pdf
├── CA2
│   ├── Q1
│   │   └── 1.c
│   ├── Q2
│   │   ├── CMakeLists.txt
│   │   └── main.cpp
│   ├── Q3
│   │   ├── 3.cpp
│   │   └── CMakeLists.txt
│   ├── Q4
│   │   └── nn.cpp
│   ├── PP-CA2.pdf
│   └── Report.pdf
├── CA3
│   ├── Q1-1
│   │   └── 11111.c
│   ├── Q1-2
│   │   ├── base.jpg
│   │   ├── CMakeLists.txt
│   │   ├── main.cpp
│   │   └── watermark.png
│   ├── Q1-3
│   │   ├── CMakeLists.txt
│   │   ├── magnitude_hybrid.jpg
│   │   ├── magnitude_openmp.jpg
│   │   ├── magnitude_parallel.jpg
│   │   ├── magnitude_serial.jpg
│   │   └── sobel_edge_detection.cpp
│   ├── Q1-4
│   │   └── nn.cpp
│   ├── Q2
│   │   ├── CMakeLists.txt
│   │   └── main.cpp
│   ├── PP-CA3.pdf
│   └── report.pdf
├── CA4
│   ├── CMakeLists.txt
│   ├── main.cpp
│   ├── PP-CA4.pdf
│   └── report.pdf
├── CA5
│   ├── Intern_Code.c
│   ├── PP-CA5.pdf
│   ├── report.pdf
│   └── sobhan-parallel.cpp
├── CA6
│   ├── img.png
│   ├── PP-CA6.pdf
│   ├── Q1.cu
│   ├── Q2.cu
│   ├── report.pdf
│   └── Template.png