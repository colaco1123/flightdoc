cmake_minimum_required(VERSION 3.14)
project(flightdoc_native LANGUAGES CXX)

# Blackbox frame decoder core used by flightdoc.formats._bbcore.
# The Python extension is built by setup.py; this file builds the same core
# as a plain C++ library with its unit tests:
#
#   cmake -S native -B native/build && cmake --build native/build
#   ctest --test-dir native/build --output-on-failure

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(BBCORE_SANITIZE "Build with AddressSanitizer and UBSan" OFF)

add_library(bbcore STATIC src/bbcore.cpp)
target_include_directories(bbcore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
set_target_properties(bbcore PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(MSVC)
  target_compile_options(bbcore PRIVATE /W4)
else()
  target_compile_options(bbcore PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wno-sign-conversion)
endif()

if(BBCORE_SANITIZE AND NOT MSVC)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
  target_compile_options(bbcore PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=all)
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(test_bbcore tests/test_bbcore.cpp)
  target_link_libraries(test_bbcore PRIVATE bbcore)
  add_test(NAME bbcore_unit COMMAND test_bbcore)
endif()
