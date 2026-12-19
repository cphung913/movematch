cmake_minimum_required(VERSION 3.28)
project(movematch LANGUAGES CXX)

# Top level only: options, toolchain, dependencies, directory wiring.
# Every add_library / add_executable / target_link_libraries line lives in the
# per-target CMakeLists.txt files.

option(MM_WITH_OPENCV "Find OpenCV and build mm_frontend and mm_app" ON)
option(MM_BUILD_ORACLE_TESTS "Build tests/oracle (needs OpenCV)" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor)

include_directories("${PROJECT_SOURCE_DIR}/include")

if(MM_BUILD_ORACLE_TESTS AND NOT MM_WITH_OPENCV)
  message(FATAL_ERROR "MM_BUILD_ORACLE_TESTS needs MM_WITH_OPENCV=ON")
endif()

# Adds a directory once it has a CMakeLists.txt, so the tree configures from day 1.
function(mm_add_subdirectory dir)
  if(EXISTS "${PROJECT_SOURCE_DIR}/${dir}/CMakeLists.txt")
    add_subdirectory("${dir}")
  else()
    message(STATUS "movematch: ${dir}/CMakeLists.txt not written yet, skipping")
  endif()
endfunction()

# Prints the version that was found and warns when it is not the expected one.
function(mm_report name found expected)
  message(STATUS "movematch: ${name} ${found}")
  if(NOT found VERSION_EQUAL expected)
    message(WARNING "${name} is ${found}, expected ${expected}")
  endif()
endfunction()

message(STATUS "movematch: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}, CMake ${CMAKE_VERSION}")

# No version argument: a 3.x request does not match Eigen 5 (Eigen issue #2972).
find_package(Eigen3 REQUIRED NO_MODULE)
mm_report(Eigen "${Eigen3_VERSION}" 5.0.1)

# Eigen-only targets are added before anything else is found.
mm_add_subdirectory(src/core)
mm_add_subdirectory(src/export)

find_package(nlohmann_json REQUIRED)
mm_report(nlohmann_json "${nlohmann_json_VERSION}" 3.12.0)
mm_add_subdirectory(src/io)

find_package(Ceres REQUIRED)
mm_report(Ceres "${Ceres_VERSION}" 2.2.0)
mm_add_subdirectory(src/ba_ceres)

if(MM_WITH_OPENCV)
  find_package(OpenCV REQUIRED)
  mm_report(OpenCV "${OpenCV_VERSION}" 5.1.0)
  mm_add_subdirectory(src/frontend)
  mm_add_subdirectory(apps)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED CONFIG)
  mm_report(GoogleTest "${GTest_VERSION}" 1.18.0)
  include(GoogleTest)

  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME boundaries
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/check_boundaries.py")

  mm_add_subdirectory(tests/core)
  if(MM_BUILD_ORACLE_TESTS)
    mm_add_subdirectory(tests/oracle)
  endif()
endif()
