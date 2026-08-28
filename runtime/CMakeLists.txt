# M5 D1：分段 TensorRT engine 延迟基准（非完整 Occ 端到端）。
#
# 需要 OCCUDEPLOY_HAS_TENSORRT（TENSORRT_INCLUDE_DIR / TENSORRT_LIB_DIR）。

find_package(JPEG REQUIRED)

add_library(occu_runtime STATIC
  src/camera_geometry.cpp
  src/cost_volume.cu
  src/engine_runner.cpp
  src/geometry_ranks.cu
  src/jpeg_decode.cpp
  src/platform.cpp
  src/pipeline.cpp
  src/tensor_ops.cu
)
target_include_directories(occu_runtime
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TENSORRT_INCLUDE_DIR}
)
target_link_directories(occu_runtime PUBLIC ${TENSORRT_LIB_DIR})
target_link_libraries(occu_runtime PUBLIC nvinfer CUDA::cudart CUDA::nvToolsExt JPEG::JPEG)
set_target_properties(occu_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_target_properties(occu_runtime PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_features(occu_runtime PUBLIC cxx_std_17)

add_executable(occu_bench_runtime apps/occu_bench_runtime.cpp)
target_link_libraries(occu_bench_runtime PRIVATE occu_runtime ${CMAKE_DL_LIBS})
# pip wheel 的 libnvinfer.so.11 通常不在默认搜索路径；BUILD_RPATH 指向 TENSORRT_LIB_DIR。
set_target_properties(occu_bench_runtime PROPERTIES
  BUILD_RPATH "${TENSORRT_LIB_DIR}"
  INSTALL_RPATH "${TENSORRT_LIB_DIR}")

add_executable(occu_geometry_validate apps/occu_geometry_validate.cpp)
target_link_libraries(occu_geometry_validate PRIVATE occu_runtime)
set_target_properties(occu_geometry_validate PROPERTIES
  BUILD_RPATH "${TENSORRT_LIB_DIR}"
  INSTALL_RPATH "${TENSORRT_LIB_DIR}")
add_test(
  NAME occu_geometry_golden
  COMMAND occu_geometry_validate
          "${CMAKE_SOURCE_DIR}/export/hybrid_io/frame_0001")
set_tests_properties(occu_geometry_golden PROPERTIES SKIP_RETURN_CODE 77)

add_executable(occu_infer_e2e apps/occu_infer_e2e.cpp)
target_link_libraries(occu_infer_e2e PRIVATE occu_runtime ${CMAKE_DL_LIBS})
set_target_properties(occu_infer_e2e PROPERTIES
  BUILD_RPATH "${TENSORRT_LIB_DIR}"
  INSTALL_RPATH "${TENSORRT_LIB_DIR}")
add_test(
  NAME occu_e2e_smoke
  COMMAND occu_infer_e2e
          --dump-dir "${CMAKE_SOURCE_DIR}/export/hybrid_io"
          --engines-dir "${CMAKE_SOURCE_DIR}/export/engines"
          --plugin
          "${CMAKE_BINARY_DIR}/plugins/voxel_pool_v3/libvoxel_pool_v3_plugin.so"
          --start-frame 1 --frames 1 --iterations 1 --input-iterations 1
          --json "${CMAKE_SOURCE_DIR}/evidence/M5/cpp_e2e_ctest.json")

add_executable(
  occu_preprocess_validate apps/occu_preprocess_validate.cpp)
target_link_libraries(occu_preprocess_validate PRIVATE occu_runtime)
add_test(
  NAME occu_jpeg_preprocess_golden
  COMMAND occu_preprocess_validate
          "${CMAKE_SOURCE_DIR}/export/hybrid_io/frame_0000")
set_tests_properties(
  occu_jpeg_preprocess_golden PROPERTIES SKIP_RETURN_CODE 77)

add_executable(occu_runtime_tests tests/runtime_tests.cpp)
target_link_libraries(occu_runtime_tests PRIVATE occu_runtime)
add_test(NAME occu_runtime_unit COMMAND occu_runtime_tests)
