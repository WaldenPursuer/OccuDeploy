add_library(bevpool_kernels STATIC src/bevpool_kernels.cu)
target_include_directories(bevpool_kernels PUBLIC include)
target_link_libraries(bevpool_kernels PUBLIC CUDA::cudart)
# 静态库要链入 TensorRT 插件共享库
set_target_properties(bevpool_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(bevpool_test tests/bevpool_test.cpp)
target_link_libraries(bevpool_test PRIVATE bevpool_kernels)

add_test(NAME bevpool_small
         COMMAND bevpool_test --golden ${CMAKE_SOURCE_DIR}/tests/golden/bevpool_small)
add_test(NAME bevpool_nusc_like
         COMMAND bevpool_test --golden ${CMAKE_SOURCE_DIR}/tests/golden/bevpool_nusc_like)
set_tests_properties(bevpool_small bevpool_nusc_like PROPERTIES SKIP_RETURN_CODE 77)

if(OCCUDEPLOY_HAS_TENSORRT)
  add_library(voxel_pool_v3_plugin SHARED src/voxel_pool_plugin.cpp)
  target_include_directories(voxel_pool_v3_plugin PRIVATE include ${TENSORRT_INCLUDE_DIR})
  target_link_directories(voxel_pool_v3_plugin PRIVATE ${TENSORRT_LIB_DIR})
  target_link_libraries(voxel_pool_v3_plugin PRIVATE bevpool_kernels nvinfer)
  set_target_properties(voxel_pool_v3_plugin PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
