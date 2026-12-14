include(cc_library)

add_subdirectory("${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/atb_adapter"
  "${CMAKE_BINARY_DIR}/xllm-kernel/atb_adapter")
add_subdirectory("${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/triton_adapter"
  "${CMAKE_BINARY_DIR}/xllm-kernel/triton_adapter")

add_subdirectory(tilelang)

add_subdirectory(xllm_ops)

# Native AscendC fused sampling & speculative rejection sampling kernels.
set(_npu_sampling_toolkit_root "$ENV{NPU_HOME_PATH}")
if(NOT _npu_sampling_toolkit_root)
  set(_npu_sampling_toolkit_root "$ENV{ASCEND_HOME_PATH}")
endif()
if(NOT _npu_sampling_toolkit_root)
  set(_npu_sampling_toolkit_root "/usr/local/Ascend/ascend-toolkit/latest")
endif()
find_program(XLLM_NPU_BISHENG_EXECUTABLE
  NAMES bisheng
  HINTS
    "${_npu_sampling_toolkit_root}/bin"
    "${_npu_sampling_toolkit_root}/compiler/ccec_compiler/bin"
    "${_npu_sampling_toolkit_root}/tools/ccec_compiler/bin"
)
if(NOT XLLM_NPU_BISHENG_EXECUTABLE)
  message(FATAL_ERROR "bisheng compiler not found for npu_sampling_kernels (toolkit=${_npu_sampling_toolkit_root})")
endif()
set(_npu_sampling_arch "dav-2201")
if(DEFINED ENV{SOC_VERSION} AND "$ENV{SOC_VERSION}" MATCHES "950|910_95")
  set(_npu_sampling_arch "dav-c310")
endif()
set(_npu_sampling_obj "${CMAKE_CURRENT_BINARY_DIR}/sampling_kernels.o")
add_custom_command(
  OUTPUT "${_npu_sampling_obj}"
  COMMAND "${XLLM_NPU_BISHENG_EXECUTABLE}"
    "--npu-arch=${_npu_sampling_arch}"
    -O2 -std=c++17 -xasc -fPIC
    "-I${_npu_sampling_toolkit_root}/include"
    "-I${_npu_sampling_toolkit_root}/asc/include"
    "-I${_npu_sampling_toolkit_root}/include/experiment/runtime"
    "-I${_npu_sampling_toolkit_root}/compiler/tikcpp"
    "-I${_npu_sampling_toolkit_root}/compiler/tikcpp/tikcfw"
    "-I${_npu_sampling_toolkit_root}/compiler/tikcpp/tikcfw/impl"
    "-I${_npu_sampling_toolkit_root}/compiler/tikcpp/tikcfw/interface"
    "-I${_npu_sampling_toolkit_root}/tikcpp"
    "-I${_npu_sampling_toolkit_root}/tikcpp/tikcfw"
    "-I${_npu_sampling_toolkit_root}/tikcpp/tikcfw/impl"
    "-I${_npu_sampling_toolkit_root}/tikcpp/tikcfw/interface"
    "-I${CMAKE_CURRENT_SOURCE_DIR}"
    -c "${CMAKE_CURRENT_SOURCE_DIR}/sampling_kernels.cpp"
    -o "${_npu_sampling_obj}"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/sampling_kernels.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/sampling_kernels_launcher.h"
  COMMENT "Compiling AscendC NPU sampling kernels (${_npu_sampling_arch})"
  VERBATIM
)
set_source_files_properties("${_npu_sampling_obj}" PROPERTIES
  GENERATED TRUE
  EXTERNAL_OBJECT TRUE
)

cc_library(
  NAME
    npu_sampling_kernels
  HDRS
    sampling.h
    sampling_kernels_launcher.h
  SRCS
    sampling.cpp
    "${_npu_sampling_obj}"
  DEPS
    torch
    torch_npu
    glog::glog
)
target_link_libraries(npu_sampling_kernels
  PUBLIC
    "${_npu_sampling_toolkit_root}/lib64/libascendc_runtime.a"
    "${_npu_sampling_toolkit_root}/lib64/libascendcl.so"
    "${_npu_sampling_toolkit_root}/lib64/libruntime.so"
    "${_npu_sampling_toolkit_root}/lib64/libplatform.so"
    "${_npu_sampling_toolkit_root}/lib64/libc_sec.so"
    "${_npu_sampling_toolkit_root}/lib64/libprofapi.so"
    "${_npu_sampling_toolkit_root}/lib64/libmmpa.so"
    unified_dlog
    m
    dl
)

# Keep this adapter's cache separate from torch_npu's incompatible TLS cache.
set_source_files_properties(rope.cpp PROPERTIES
  COMPILE_OPTIONS "-fvisibility=hidden"
)

cc_library(
  NAME
    npu_kernels
  HDRS
    npu_ops_api.h
    aclnn/pytorch_npu_helper.hpp
  SRCS
    active.cpp
    attention.cpp
    fused_layernorm.cpp
    npu_adalayernorm.cpp
    matmul.cpp
    matmul_reduce_scatter.cpp
    npu_causal_conv1d.cpp
    npu_fused_infer_attention.cpp
    npu_gemma_rms_norm.cpp
    npu_block_sparse_attention.cpp
    npu_rain_fusion_attention.cpp
    npu_grouped_matmul.cpp
    npu_moe_gating_topk_softmax.cpp
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/mega_moe.cpp"
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/dispatch_ffn_combine.cpp"
    "${PROJECT_SOURCE_DIR}/xllm-kernel/csrc/npu/dispatch_gmm_combine_decode.cpp"
    npu_moe_distribute_combine_v2.cpp
    npu_moe_distribute_dispatch_v2.cpp
    npu_moe_init_routing_v2.cpp
    npu_moe_token_unpermute.cpp
    rope.cpp
    npu_recurrent_gated_delta_rule.cpp
    utils.cpp
    w4a8_dynamic_moe_preprocess.cpp
    npu_ops_library.cpp
  INCLUDES
    "${PROJECT_SOURCE_DIR}/xllm-kernel"
    "$ENV{PYTORCH_NPU_INSTALL_PATH}/include/third_party/op-plugin"
  DEPS
    :util
    :atb_adapter
    :tilelang_kernels
    :npu_sampling_kernels
    xllm_ops
    nnopbase
    # The monolithic opapi duplicates CANN 9.3 split-library metadata at exit.
    opapi_nn
    :platform
    platform_npu
)
