include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
  GIT_SHALLOW TRUE
  FIND_PACKAGE_ARGS NAMES GTest)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

include(GoogleTest)
foreach(name cscv combinations sharpe_sums)
  add_executable(${name}_test test_${name}.cpp)
  target_link_libraries(${name}_test PRIVATE backtest_audit_core GTest::gtest_main)
  gtest_discover_tests(${name}_test)
endforeach()
