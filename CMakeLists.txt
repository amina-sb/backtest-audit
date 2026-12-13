cmake_minimum_required(VERSION 3.24)
project(backtest_audit_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BACKTEST_AUDIT_BUILD_TESTS "Build the C++ unit tests" OFF)
option(BACKTEST_AUDIT_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(BACKTEST_AUDIT_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(backtest_audit_core STATIC cpp/src/cscv.cpp)
target_include_directories(backtest_audit_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
set_target_properties(backtest_audit_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(MSVC)
  target_compile_options(backtest_audit_core PRIVATE /W4)
else()
  target_compile_options(backtest_audit_core PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif()

if(BACKTEST_AUDIT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()
