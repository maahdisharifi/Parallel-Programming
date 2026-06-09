cmake_minimum_required(VERSION 3.10)
project(OpenCVTest)

# set(CMAKE_CXX_STANDARD 17)

# Tell CMake where OpenCV is installed
# set(OpenCV_DIR "D:/University/ParallelProgramming/opencv/opencv/build/x64/vc16")  # or "vc16" if built with MSVC
set(OpenCV_DIR "D:/University/ParallelProgramming/opencv/opencv/build_mingw")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -msse4.1")
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

add_executable(OpenCVTest main.cpp)
target_link_libraries(OpenCVTest ${OpenCV_LIBS})
