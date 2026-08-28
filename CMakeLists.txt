cmake_minimum_required(VERSION 3.22)
project(OccuDeploy LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(OCCUDEPLOY_TARGET_PLATFORM "desktop" CACHE STRING
    "Deployment platform recorded in build metadata")
message(STATUS "OccuDeploy target platform: ${OCCUDEPLOY_TARGET_PLATFORM}")

# 面向 Jetson 移植的工程约束：同时生成 Orin(sm_87) 与 Ada(sm_89) 的 SASS。
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "87;89")
endif()

find_package(CUDAToolkit REQUIRED)

# TensorRT：优先环境变量 TENSORRT_INCLUDE_DIR / TENSORRT_LIB_DIR
# （pip wheel 提供 .so，头文件来自 NVIDIA/TensorRT OSS 对应版本）。
set(TENSORRT_INCLUDE_DIR "$ENV{TENSORRT_INCLUDE_DIR}" CACHE PATH "TensorRT headers")
set(TENSORRT_LIB_DIR "$ENV{TENSORRT_LIB_DIR}" CACHE PATH "TensorRT libraries")
if(NOT EXISTS "${TENSORRT_INCLUDE_DIR}/NvInfer.h")
  foreach(candidate /usr/include/aarch64-linux-gnu /usr/include)
    if(EXISTS "${candidate}/NvInfer.h")
      set(TENSORRT_INCLUDE_DIR "${candidate}" CACHE PATH "TensorRT headers" FORCE)
      break()
    endif()
  endforeach()
endif()
if(EXISTS "${TENSORRT_INCLUDE_DIR}/NvInfer.h")
  set(OCCUDEPLOY_HAS_TENSORRT ON)
  message(STATUS "TensorRT headers: ${TENSORRT_INCLUDE_DIR}")
else()
  set(OCCUDEPLOY_HAS_TENSORRT OFF)
  message(WARNING "TensorRT not found; building CUDA kernels/tests only")
endif()

enable_testing()
add_subdirectory(plugins/voxel_pool_v3)

if(OCCUDEPLOY_HAS_TENSORRT)
  add_subdirectory(runtime)
endif()
