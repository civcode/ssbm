cmake_minimum_required(VERSION 3.10)
project(SparseStereoBM)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find dependencies
find_package(OpenCV REQUIRED)
find_package(TBB REQUIRED)

# Include directories
include_directories(include ${OpenCV_INCLUDE_DIRS})

# Source files for the library
set(LIB_SOURCES
    src/SparseStereoBM.cpp
    src/SparseStereoBM_AVX2.cpp
    src/SparseStereoBM_AVX512.cpp
)

# Create the library
add_library(SparseStereoBM SHARED ${LIB_SOURCES})
target_link_libraries(SparseStereoBM ${OpenCV_LIBS} TBB::tbb)

# Set compiler flags for AVX2 and AVX512
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(SparseStereoBM PRIVATE -mavx2 -mavx512f)
endif()

# Create the benchmark executable
add_executable(benchmark benchmark.cpp)
target_link_libraries(benchmark SparseStereoBM ${OpenCV_LIBS} TBB::tbb)

# Set compiler flags for the benchmark as well
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(benchmark PRIVATE -mavx2 -mavx512f)
endif()
