cmake_minimum_required(VERSION 3.16)
project(qwen_rdk_bpu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenMP REQUIRED)

add_executable(qwen_rdk_engine
    src/main.cpp
)

target_include_directories(qwen_rdk_engine PRIVATE
    /usr/include
    /usr/include/dnn
    src
)

target_compile_options(qwen_rdk_engine PRIVATE
    -O3
    -mcpu=cortex-a53
    -ffast-math
    -Wall
    -Wextra
)

target_link_directories(qwen_rdk_engine PRIVATE
    /usr/lib/hbbpu
    /usr/lib
)

target_link_libraries(qwen_rdk_engine PRIVATE
    dnn
    hbmem
    ion
    alog
    OpenMP::OpenMP_CXX
    pthread
    dl
)

