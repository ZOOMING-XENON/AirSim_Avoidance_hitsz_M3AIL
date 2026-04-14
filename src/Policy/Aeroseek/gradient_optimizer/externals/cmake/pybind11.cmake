# --- 原有的 ExternalProject_Add 和 execute_process 全部删掉 ---

message(STATUS "Using local Pybind11 from externals/pkgs/pybind11-src")

# 1. 定义本地源代码路径
set(PYBIND11_SOURCE_DIR "${PROJECT_SOURCE_DIR}/externals/pkgs/pybind11-src")

# 2. 检查该路径是否存在（防止手抖放错地方）
if(NOT EXISTS "${PYBIND11_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "找不到 pybind11 源码，请确认已放置在: ${PYBIND11_SOURCE_DIR}")
endif()

# 3. 设置变量并包含子目录
set(PYBIND11_INCLUDE_DIR "${PYBIND11_SOURCE_DIR}/include")

# 关键：直接添加子目录，不再通过 ExternalProject 下载
add_subdirectory("${PYBIND11_SOURCE_DIR}" 
                 "${PROJECT_SOURCE_DIR}/externals/pkgs/pybind11-bin" 
                 EXCLUDE_FROM_ALL)

# 4. 包含头文件
include_directories(SYSTEM "${PYBIND11_INCLUDE_DIR}")

message(STATUS "Pybind11 local configuration complete!")