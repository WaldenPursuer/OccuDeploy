cmake_minimum_required(VERSION 3.22)
project(occu_deploy_ros)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

# Optional: link prebuilt OccPipeline (default OFF).
option(OCCUDEPLOY_WITH_RUNTIME
  "Link occu_runtime / OccPipeline into the ROS node" OFF)

if(NOT DEFINED OCCUDEPLOY_ROOT)
  get_filename_component(OCCUDEPLOY_ROOT
    "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
endif()

set(OCCUDEPLOY_RUNTIME_LIB
  "${OCCUDEPLOY_ROOT}/build/x86-release/runtime/liboccu_runtime.a"
  CACHE FILEPATH "Prebuilt liboccu_runtime.a")
set(TENSORRT_INCLUDE_DIR
  "$ENV{TENSORRT_INCLUDE_DIR}"
  CACHE PATH "TensorRT headers")
set(TENSORRT_LIB_DIR
  "$ENV{TENSORRT_LIB_DIR}"
  CACHE PATH "TensorRT libraries")
if(NOT TENSORRT_INCLUDE_DIR OR TENSORRT_INCLUDE_DIR STREQUAL "")
  set(TENSORRT_INCLUDE_DIR
    "${OCCUDEPLOY_ROOT}/third_party/TensorRT-OSS/include")
endif()
if(NOT TENSORRT_LIB_DIR OR TENSORRT_LIB_DIR STREQUAL "")
  set(TENSORRT_LIB_DIR "${OCCUDEPLOY_ROOT}/third_party/trt_libs")
endif()

add_library(occupancy_node_component SHARED src/occupancy_node.cpp)
target_include_directories(occupancy_node_component PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
ament_target_dependencies(occupancy_node_component
  rclcpp rclcpp_components sensor_msgs nav_msgs std_msgs tf2_ros)

if(OCCUDEPLOY_WITH_RUNTIME)
  if(NOT EXISTS "${OCCUDEPLOY_RUNTIME_LIB}")
    message(FATAL_ERROR
      "OCCUDEPLOY_WITH_RUNTIME=ON but missing ${OCCUDEPLOY_RUNTIME_LIB}. "
      "Build runtime first (cmake --build build/x86-release).")
  endif()
  if(NOT EXISTS "${TENSORRT_INCLUDE_DIR}/NvInfer.h")
    message(FATAL_ERROR
      "TensorRT headers not found at ${TENSORRT_INCLUDE_DIR}")
  endif()

  # Match main OccuDeploy x86-release CUDA toolchain (Ada / Orin arches).
  if(EXISTS "/usr/local/cuda-12.4/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda-12.4/bin/nvcc")
  elseif(EXISTS "/usr/local/cuda/bin/nvcc")
    set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES "89" CACHE STRING "CUDA arch for ROS device link" FORCE)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  find_package(JPEG REQUIRED)

  target_sources(occupancy_node_component PRIVATE src/hybrid_frame.cpp)
  target_compile_definitions(occupancy_node_component
    PRIVATE OCCUDEPLOY_WITH_RUNTIME=1)
  target_include_directories(occupancy_node_component PRIVATE
    "${OCCUDEPLOY_ROOT}/runtime/include"
    "${TENSORRT_INCLUDE_DIR}")
  target_link_directories(occupancy_node_component PRIVATE
    "${TENSORRT_LIB_DIR}")
  # Static CUDA lib inside a shared ROS component needs device-symbol resolve.
  set_property(TARGET occupancy_node_component PROPERTY CUDA_ARCHITECTURES 89)
  set_target_properties(occupancy_node_component PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    BUILD_RPATH "${TENSORRT_LIB_DIR}"
    INSTALL_RPATH "${TENSORRT_LIB_DIR}")
  target_link_libraries(occupancy_node_component
    "${OCCUDEPLOY_RUNTIME_LIB}"
    nvinfer
    CUDA::cudart
    CUDA::nvToolsExt
    JPEG::JPEG
    ${CMAKE_DL_LIBS})
  message(STATUS
    "OCCUDEPLOY_WITH_RUNTIME=ON linked ${OCCUDEPLOY_RUNTIME_LIB} "
    "cuda=${CMAKE_CUDA_COMPILER}")
endif()

rclcpp_components_register_node(occupancy_node_component
  PLUGIN "occu_deploy_ros::OccupancyNode"
  EXECUTABLE occupancy_node)

install(TARGETS occupancy_node_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY launch config rviz DESTINATION share/${PROJECT_NAME})

ament_package()
