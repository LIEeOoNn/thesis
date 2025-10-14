cmake_minimum_required(VERSION 3.27)

project(RIFTCast LANGUAGES C CXX VERSION 1.0)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

# enable_language(CUDA)
# set(CMAKE_CUDA_ARCHITECTURES "native")
# string(APPEND CMAKE_CUDA_FLAGS " -use_fast_math")

# # Set output dir to bin because atcg_framework will copy its dlls automatically here. Otherwise, do so manually
# set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)

# set(ATCG_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
# add_subdirectory(external/atcg_lib)

# string(APPEND CMAKE_CUDA_FLAGS " --extended-lambda")
# set(TORCHHULL_BUILD_BINDINGS OFF CACHE BOOL "" FORCE)
# add_subdirectory(external/torchhull/src/torchhull/_C)

# set(MASKCOMPRESSION_BUILD_BINDINGS OFF CACHE BOOL "" FORCE)
# add_subdirectory(external/maskcompression/src/maskcompression/_C)

add_subdirectory(RIFTCast/src/riftcast/_C)

# ATCG_add_executable(MyApp target_name source.cpp)

add_subdirectory(src)