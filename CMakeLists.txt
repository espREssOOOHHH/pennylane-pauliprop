cmake_minimum_required(VERSION 3.25...4.4)

project(pennylane_pauliprop VERSION 0.0.2 LANGUAGES CXX)

option(PAULIPROP_ENABLE_OPENMP "Enable OpenMP parallel kernels when available" OFF)
option(PAULIPROP_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(PAULIPROP_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(PAULIPROP_BUILD_PYTHON "Build the nanobind Python extension" ON)
option(PAULIPROP_BUILD_TESTS "Build the C++ unit tests" OFF)
option(PAULIPROP_BUILD_BENCHMARKS "Build native scaling benchmarks" OFF)

if(PAULIPROP_ENABLE_SANITIZERS AND PAULIPROP_ENABLE_TSAN)
    message(FATAL_ERROR "ASan/UBSan and TSan require separate builds")
endif()

find_package(Threads REQUIRED)
add_library(pauliprop_core INTERFACE)
target_link_libraries(pauliprop_core INTERFACE Threads::Threads)
target_include_directories(
    pauliprop_core
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
        $<INSTALL_INTERFACE:include>
)
target_compile_features(pauliprop_core INTERFACE cxx_std_20)
# Project diagnostics and instrumentation are private to targets we build.
# Consumers of the header-only core retain their own warning policy.
function(pauliprop_configure_target target)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
        if(PAULIPROP_ENABLE_SANITIZERS)
            target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
            target_link_options(${target} PRIVATE -fsanitize=address,undefined)
        elseif(PAULIPROP_ENABLE_TSAN)
            target_compile_options(${target} PRIVATE -fsanitize=thread -fno-omit-frame-pointer)
            target_link_options(${target} PRIVATE -fsanitize=thread)
        endif()
    elseif(PAULIPROP_ENABLE_SANITIZERS OR PAULIPROP_ENABLE_TSAN)
        message(FATAL_ERROR "Sanitizer builds require Clang or GCC")
    endif()
endfunction()

if(PAULIPROP_BUILD_PYTHON)
    if(DEFINED Python_EXECUTABLE AND NOT DEFINED Python_ROOT_DIR)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import sys; print(sys.base_prefix)"
            OUTPUT_VARIABLE PAULIPROP_PYTHON_ROOT
            OUTPUT_STRIP_TRAILING_WHITESPACE
            COMMAND_ERROR_IS_FATAL ANY
        )
        set(Python_ROOT_DIR "${PAULIPROP_PYTHON_ROOT}" CACHE PATH "Python base prefix")
    endif()

    find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_VARIABLE nanobind_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    find_package(nanobind CONFIG REQUIRED PATHS "${nanobind_DIR}" NO_DEFAULT_PATH)

    nanobind_add_module(_core NB_STATIC cpp/bindings.cpp)
    target_link_libraries(_core PRIVATE pauliprop_core)
    target_compile_definitions(_core PRIVATE PAULIPROP_VERSION="${PROJECT_VERSION}")
    pauliprop_configure_target(_core)
    install(TARGETS _core LIBRARY DESTINATION pennylane_pauliprop)
endif()

if(PAULIPROP_BUILD_BENCHMARKS)
    add_executable(pauliprop_bench benchmarks/propagation_scaling.cpp)
    target_link_libraries(pauliprop_bench PRIVATE pauliprop_core)
    pauliprop_configure_target(pauliprop_bench)
endif()

install(DIRECTORY cpp/include/ DESTINATION include)

if(PAULIPROP_ENABLE_OPENMP)
    find_package(OpenMP COMPONENTS CXX REQUIRED)
    target_link_libraries(pauliprop_core INTERFACE OpenMP::OpenMP_CXX)
endif()

if(PAULIPROP_BUILD_TESTS)
    enable_testing()
    find_package(Catch2 3 CONFIG REQUIRED)

    add_executable(
        pauliprop_tests
        cpp/tests/test_toolchain.cpp
        cpp/tests/test_ordered_workers.cpp
        cpp/tests/test_gradient.cpp
        cpp/tests/test_pauli_algebra.cpp
        cpp/tests/test_clifford.cpp
        cpp/tests/test_pauli_rotation.cpp
        cpp/tests/test_propagation.cpp
        cpp/tests/test_pauli_sum.cpp
    )
    target_link_libraries(pauliprop_tests PRIVATE pauliprop_core Catch2::Catch2WithMain)
    pauliprop_configure_target(pauliprop_tests)

    include(Catch)
    catch_discover_tests(pauliprop_tests)
endif()

