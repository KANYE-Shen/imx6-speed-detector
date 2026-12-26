cmake_minimum_required(VERSION 3.10)
project(imx6_speed_detector LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" target_cpu)
set(arm32 OFF)
if(target_cpu MATCHES "^(arm64|aarch64)")
    set(arm32 OFF)
elseif(target_cpu MATCHES "^(armv7.*|armv6.*|armhf|arm)$")
    set(arm32 ON)
endif()
option(USE_IMX6_HW "Enable i.MX6 hardware HAL by default" ${arm32})

find_package(Qt5 REQUIRED COMPONENTS Core Gui Widgets)
find_package(OpenCV REQUIRED)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
find_package(OpenMP QUIET)
set(NCNN_ROOT "" CACHE PATH "ncnn installation prefix")
find_package(ncnn QUIET HINTS "${NCNN_ROOT}" ENV NCNN_ROOT)

add_executable(imx6_speed_detector
    include/detector.hpp
    include/speed_tracker.hpp
    include/hardware_hal.hpp
    include/main_window.hpp
    include/live_tracker.hpp
    src/live_tracker.cpp
    src/detector.cpp
    src/speed_tracker.cpp
    src/hardware_hal.cpp
    src/main_window.cpp
    src/main.cpp
)
target_compile_definitions(imx6_speed_detector PRIVATE
    DEFAULT_USE_IMX6_HW=$<BOOL:${USE_IMX6_HW}> QT_NO_KEYWORDS)
if(MSVC)
    target_compile_options(imx6_speed_detector PRIVATE /O2 /utf-8)
else()
    target_compile_options(imx6_speed_detector PRIVATE -O3)
    if(arm32)
        target_compile_options(imx6_speed_detector PRIVATE
            -march=armv7-a -mfpu=neon -mfloat-abi=hard)
    endif()
endif()

target_include_directories(imx6_speed_detector PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(imx6_speed_detector PRIVATE
    Qt5::Core Qt5::Gui Qt5::Widgets ${OpenCV_LIBS})

if(TARGET ncnn::ncnn)
    target_link_libraries(imx6_speed_detector PRIVATE ncnn::ncnn)
elseif(TARGET ncnn)
    target_link_libraries(imx6_speed_detector PRIVATE ncnn)
else()
    find_package(PkgConfig QUIET)
    if(PKG_CONFIG_FOUND)
        pkg_check_modules(PC_NCNN QUIET ncnn)
    endif()
    find_path(NCNN_INCLUDE_DIR NAMES net.h
        HINTS ${NCNN_ROOT} ENV NCNN_ROOT ${PC_NCNN_INCLUDE_DIRS}
        PATH_SUFFIXES include/ncnn include ncnn)
    find_library(NCNN_LIBRARY NAMES ncnn
        HINTS ${NCNN_ROOT} ENV NCNN_ROOT ${PC_NCNN_LIBRARY_DIRS}
        PATH_SUFFIXES lib lib64 lib/${CMAKE_LIBRARY_ARCHITECTURE})
    if(NOT NCNN_INCLUDE_DIR OR NOT NCNN_LIBRARY)
        message(FATAL_ERROR "Cannot find ncnn. Set ncnn_DIR or NCNN_ROOT to the installed package or prefix.")
    endif()
    target_include_directories(imx6_speed_detector PRIVATE ${NCNN_INCLUDE_DIR})
    target_link_libraries(imx6_speed_detector PRIVATE ${NCNN_LIBRARY})
    if(PC_NCNN_FOUND)
        target_compile_options(imx6_speed_detector PRIVATE ${PC_NCNN_CFLAGS_OTHER})
        target_link_libraries(imx6_speed_detector PRIVATE ${PC_NCNN_LDFLAGS_OTHER})
    endif()
endif()

# Static ncnn archives need their runtime libraries after the archive.
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(imx6_speed_detector PRIVATE OpenMP::OpenMP_CXX)
endif()
target_link_libraries(imx6_speed_detector PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(imx6_speed_detector PRIVATE pthread)
endif()

option(BUILD_TESTING "Build the hardware-free alarm regression test" OFF)
if(BUILD_TESTING)
    enable_testing()
    add_executable(alarm_test ../tests/alarm_test.cpp src/speed_tracker.cpp src/hardware_hal.cpp)
    set_target_properties(alarm_test PROPERTIES AUTOMOC OFF)
    target_include_directories(alarm_test PRIVATE include ${OpenCV_INCLUDE_DIRS})
    add_test(NAME alarm_test COMMAND alarm_test)
endif()
