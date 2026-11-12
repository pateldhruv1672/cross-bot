cmake_minimum_required(VERSION 3.16)
project(rl_sar_bridge CXX)
# Builds rl_sar's core library sources (pinned checkout, RL_SAR_ROOT) into a stdin/stdout policy bridge.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(RL_SAR_ROOT "$ENV{HOME}/Dhruv/rl_sar" CACHE PATH "rl_sar checkout")
set(CORE "${RL_SAR_ROOT}/src/rl_sar/library/core")
find_package(Torch REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(TBB REQUIRED)
add_executable(rl_sar_bridge server.cpp
  ${CORE}/rl_sdk/rl_sdk.cpp ${CORE}/observation_buffer/observation_buffer.cpp
  ${CORE}/inference_runtime/inference_runtime.cpp ${CORE}/motion_loader/motion_loader.cpp)
target_include_directories(rl_sar_bridge PRIVATE ${CORE}/rl_sdk ${CORE}/observation_buffer ${CORE}/inference_runtime
  ${CORE}/motion_loader ${CORE}/logger ${CORE}/vector_math ${CORE}/fsm ${CORE}/loop)
target_compile_definitions(rl_sar_bridge PRIVATE USE_TORCH USE_CMAKE POLICY_DIR="${RL_SAR_ROOT}/policy")
target_link_libraries(rl_sar_bridge PRIVATE ${TORCH_LIBRARIES} yaml-cpp TBB::tbb pthread)
set_target_properties(rl_sar_bridge PROPERTIES BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib")
