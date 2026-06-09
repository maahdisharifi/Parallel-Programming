cmake_minimum_required(VERSION 3.10)
project(SobelEdgeDetection)

# Set C++ Standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find OpenCV package
find_package(OpenCV REQUIRED)

# Find OpenMP package
find_package(OpenMP REQUIRED)

# Add the executable
# Ensure the source file name matches your file (sobel_edge_detection.cpp)
add_executable(sobel_edge_detection sobel_edge_detection.cpp)

# Link OpenCV and OpenMP libraries
target_link_libraries(sobel_edge_detection 
    ${OpenCV_LIBS} 
    OpenMP::OpenMP_CXX
)

# Enable compiler optimizations (O3) and native architecture instructions (SIMD)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(sobel_edge_detection PRIVATE -O3 -march=native -fopenmp)
elseif(MSVC)
    target_compile_options(sobel_edge_detection PRIVATE /O2 /arch:AVX2 /openmp)
endif()