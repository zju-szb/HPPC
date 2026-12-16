cmake_minimum_required(VERSION 3.16)
project(HPPC LANGUAGES CXX)

find_package(Threads REQUIRED)
if(NOT EIGEN3_INCLUDE_DIR)
    find_package(Eigen3 3.3 QUIET NO_MODULE)
endif()
if(NOT TARGET Eigen3::Eigen)
    find_path(EIGEN3_INCLUDE_DIR NAMES Eigen/Core PATH_SUFFIXES eigen3)
    if(NOT EXISTS "${EIGEN3_INCLUDE_DIR}/Eigen/Core")
        message(FATAL_ERROR "Install Eigen or set EIGEN3_INCLUDE_DIR to the directory containing Eigen/Core")
    endif()
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${EIGEN3_INCLUDE_DIR}")
endif()

add_library(hppc STATIC
    src/registration.cpp
    src/triangles.cpp
    src/preselection.cpp
    src/surface_support.cpp
    src/descriptor_support.cpp
    src/point_tree.cpp
    src/local_matching.cpp
    src/ranking.cpp
    src/refinement.cpp
    third_party/scipy_kdtree/build.cxx
    third_party/scipy_kdtree/query.cxx
)
add_library(HPPC::hppc ALIAS hppc)
target_compile_features(hppc PUBLIC cxx_std_17)
target_include_directories(hppc PUBLIC include PRIVATE third_party)
target_link_libraries(hppc PRIVATE Threads::Threads Eigen3::Eigen)
target_compile_definitions(hppc PRIVATE EIGEN_DONT_PARALLELIZE NOMINMAX)
if(MSVC)
    target_compile_options(hppc PRIVATE /utf-8 /bigobj /fp:strict)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(hppc PRIVATE -ffp-contract=off)
endif()

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(hppc_standalone ON)
    include(CTest)
else()
    set(hppc_standalone OFF)
endif()
option(HPPC_BUILD_CLI "Build the hppc_register command-line tool" ${hppc_standalone})
if(HPPC_BUILD_CLI)
    add_executable(hppc_register app/main.cpp)
    target_link_libraries(hppc_register PRIVATE HPPC::hppc)
endif()

if(hppc_standalone AND BUILD_TESTING)
    add_executable(hppc_smoke tests/smoke.cpp)
    target_link_libraries(hppc_smoke PRIVATE HPPC::hppc)
    add_test(NAME registration COMMAND hppc_smoke)
    if(HPPC_BUILD_CLI)
        add_test(NAME cli_example COMMAND "${CMAKE_COMMAND}"
            "-DPROGRAM=$<TARGET_FILE:hppc_register>" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli.cmake")
    endif()
endif()
