include(cc_test)

cc_test(
  NO_NPU_RUNTIME
  NAME minimax_h3_vae_tile_window_test
  SRCS minimax_h3_vae_tile_window_test.cpp
  DEPS torch glog::glog GTest::gtest_main
)
