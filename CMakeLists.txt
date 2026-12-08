cmake_minimum_required(VERSION 3.20)
project(factor_compiler VERSION 0.1 LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_executable(factor_demo main.cpp)
target_compile_features(factor_demo PRIVATE cxx_std_20)
add_executable(factor_codegen codegen.cpp)
target_compile_features(factor_codegen PRIVATE cxx_std_20)
set_target_properties(factor_demo PROPERTIES CXX_EXTENSIONS OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(factor_demo PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(factor_codegen PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()
add_test(NAME interpreter_example COMMAND factor_demo)

# 安装 LLVM 20 开发包时，常规构建同时生成 opt 插件。默认后端可独立使用。
find_program(LLVM_CONFIG_20 llvm-config-20)
if(LLVM_CONFIG_20)
    execute_process(COMMAND ${LLVM_CONFIG_20} --includedir
        OUTPUT_VARIABLE llvm_include OUTPUT_STRIP_TRAILING_WHITESPACE)
    execute_process(COMMAND ${LLVM_CONFIG_20} --link-shared --libfiles
        OUTPUT_VARIABLE llvm_library OUTPUT_STRIP_TRAILING_WHITESPACE)
    add_library(factor_passes MODULE passes/plugin.cpp passes/scalar_passes.cpp passes/square_vectorize.cpp)
    target_include_directories(factor_passes SYSTEM PRIVATE "${llvm_include}")
    target_link_libraries(factor_passes PRIVATE "${llvm_library}")
    target_compile_features(factor_passes PRIVATE cxx_std_20)
    set_target_properties(factor_passes PROPERTIES PREFIX "" OUTPUT_NAME square_vectorize
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/square-pass")
endif()
