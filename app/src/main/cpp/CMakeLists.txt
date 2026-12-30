cmake_minimum_required(VERSION 3.22)
project(heifmerge C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

# Çözücüler depodaki değiştirilmemiş kaynak arşivlerinden derlenir; ağ gerekmez.
include(FetchContent)
set(THIRD_PARTY ${CMAKE_CURRENT_LIST_DIR}/../../../../third_party)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# SIMD kapalı: doğrulanan (FFmpeg ile bit düzeyinde aynı) taşınabilir C++ yolu bütün işlemcilerde aynıdır.
set(ENABLE_SIMD OFF CACHE BOOL "" FORCE)
set(ENABLE_SDL OFF CACHE BOOL "" FORCE)
set(ENABLE_DECODER OFF CACHE BOOL "" FORCE)
set(ENABLE_ENCODER OFF CACHE BOOL "" FORCE)
FetchContent_Declare(de265 URL ${THIRD_PARTY}/libde265-1.1.3.tar.gz
  URL_HASH SHA256=554228bd17788c99a7e63b37ab5634722190e6e2bf60c1dcb01cef328e133905 EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(de265)

# libheif, libde265'i sistemde değil bu projede bulsun.
set(DE265_INCLUDE ${CMAKE_BINARY_DIR}/de265-include)
file(MAKE_DIRECTORY ${DE265_INCLUDE}/libde265)
file(COPY ${de265_SOURCE_DIR}/libde265/de265.h DESTINATION ${DE265_INCLUDE}/libde265)
file(GLOB_RECURSE DE265_VERSION_HEADER ${de265_BINARY_DIR}/*de265-version.h)
file(COPY ${DE265_VERSION_HEADER} DESTINATION ${DE265_INCLUDE}/libde265)
set(LIBDE265_INCLUDE_DIR ${DE265_INCLUDE} CACHE PATH "" FORCE)
set(LIBDE265_LIBRARY $<TARGET_FILE:de265> CACHE STRING "" FORCE)
set(LIBDE265_INCLUDE_DIRS ${LIBDE265_INCLUDE_DIR})
set(LIBDE265_LIBRARIES ${LIBDE265_LIBRARY})

foreach(option ENABLE_PLUGIN_LOADING WITH_X265 WITH_X264 WITH_OpenH264_DECODER WITH_DAV1D WITH_AOM_DECODER
        WITH_AOM_ENCODER WITH_LIBSHARPYUV WITH_EXAMPLES WITH_GDK_PIXBUF BUILD_TESTING BUILD_DOCUMENTATION
        WITH_HEADER_COMPRESSION)
  set(${option} OFF CACHE BOOL "" FORCE)
endforeach()
FetchContent_Declare(heif URL ${THIRD_PARTY}/libheif-1.23.7.tar.gz
  URL_HASH SHA256=f7483e818503ea6224c8863e4a56ac02c7089021a98472c811c12aa19faf2475 EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(heif)
add_dependencies(heif de265)
get_directory_property(HEVC_FOUND DIRECTORY ${heif_SOURCE_DIR} DEFINITION LIBDE265_FOUND)
if(NOT HEVC_FOUND)
  message(FATAL_ERROR "libheif, libde265 olmadan yapılandırıldı; HEIC çözülemez.")
endif()

find_package(ZLIB REQUIRED)
find_package(Threads REQUIRED)
add_library(engine STATIC engine.cpp)
target_compile_options(engine PRIVATE -Wall -Wextra)
target_include_directories(engine PUBLIC ${CMAKE_CURRENT_LIST_DIR}
  PRIVATE ${heif_SOURCE_DIR}/libheif/api ${heif_BINARY_DIR} ${heif_BINARY_DIR}/libheif)
target_link_libraries(engine PRIVATE heif $<TARGET_FILE:de265> ZLIB::ZLIB Threads::Threads)

# Dikişsiz birleştirme yalnızca "dikissiz" uygulamasında vardır; OpenCV gerektirir.
option(WITH_STITCH "Örtüşen fotoğrafları hizalama" OFF)
if(WITH_STITCH)
  if(ANDROID)
    find_package(OpenCV REQUIRED CONFIG)  # Gradle'ın indirdiği org.opencv:opencv paketinden
    set(OPENCV OpenCV::opencv_java4)
  else()
    find_path(OPENCV_INCLUDE opencv2/calib3d.hpp PATH_SUFFIXES opencv4 REQUIRED)
    foreach(module core imgproc flann features2d calib3d video)
      find_library(OPENCV_${module} opencv_${module} REQUIRED)
      list(APPEND OPENCV ${OPENCV_${module}})
    endforeach()
  endif()
  add_library(stitch STATIC stitch.cpp elastic.cpp gpu.cpp)
  target_compile_options(stitch PRIVATE -Wall -Wextra)
  if(NOT ANDROID)
    target_include_directories(stitch SYSTEM PRIVATE ${OPENCV_INCLUDE})
  endif()
  target_link_libraries(stitch PUBLIC engine PRIVATE ${OPENCV} ZLIB::ZLIB EGL $<IF:$<BOOL:${ANDROID}>,GLESv3,GLESv2>)
endif()

if(ANDROID)
  add_library(heifmerge SHARED jni.cpp $<$<BOOL:${WITH_STITCH}>:stitch_jni.cpp>)
  target_link_libraries(heifmerge PRIVATE engine $<$<BOOL:${WITH_STITCH}>:stitch>)
  target_link_options(heifmerge PRIVATE -Wl,--exclude-libs,ALL -Wl,--gc-sections)
endif()

option(BUILD_TEST_CLI "Test aracı (tests/verify.py kullanır)" OFF)
if(BUILD_TEST_CLI)
  add_executable(merge_cli ${CMAKE_CURRENT_LIST_DIR}/../../../../tests/merge_cli.cpp)
  target_link_libraries(merge_cli PRIVATE engine)
  if(WITH_STITCH)
    add_executable(stitch_cli ${CMAKE_CURRENT_LIST_DIR}/../../../../tests/stitch_cli.cpp)
    target_link_libraries(stitch_cli PRIVATE stitch)
  endif()
endif()
