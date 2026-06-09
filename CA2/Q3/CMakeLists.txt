cmake_minimum_required(VERSION 3.10)
project(SobelSIMD)

# Find OpenCV
find_package(OpenCV REQUIRED)

# Add the executable
add_executable(sobel 3.cpp)

# Link OpenCV
target_include_directories(sobel PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(sobel ${OpenCV_LIBS})

# Enable SSE3 and optimizations
# We also enable SSE2 and SSE as they are prerequisites
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -msse3 -msse2 -msse")

# For MSVC (Visual Studio), the equivalent flags are /O2 and /arch:SSE2
# SSE3 is included in /arch:SSE2 for x64, or with /arch:AVX or higher
if(MSVC)
    target_compile_options(sobel PRIVATE /O2 /arch:AVX)
endif()