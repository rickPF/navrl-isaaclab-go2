# The core library, the Python module and the benchmark. The ROS package in ros2/ builds the same sources.
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
cmake_minimum_required(VERSION 3.16)
project(navrl_go2_core CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

find_package(Eigen3 REQUIRED NO_MODULE)
add_library(navrl_go2_core STATIC core/geometry.cpp core/fusion_map.cpp core/tracker.cpp core/policy.cpp core/shield.cpp
            core/guide.cpp core/navigator.cpp)
target_include_directories(navrl_go2_core PUBLIC core)
target_link_libraries(navrl_go2_core PUBLIC Eigen3::Eigen)

add_executable(navrl_bench tools/bench.cpp)
target_link_libraries(navrl_bench navrl_go2_core)

option(BUILD_PYTHON "Python module" ON)
if(BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(core_module python/bindings.cpp)
  set_target_properties(core_module PROPERTIES OUTPUT_NAME navrl_go2_core LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python)
  target_link_libraries(core_module PRIVATE navrl_go2_core)
endif()
