cmake_minimum_required(VERSION 3.24)
project(RotoForge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(MSVC)
  add_compile_options(/utf-8 /W3)
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
else()
  add_compile_options(-Wall -Wextra -Wno-deprecated-declarations)
endif()

find_package(Qt6 6.4 REQUIRED COMPONENTS Core Gui Widgets OpenGL OpenGLWidgets Svg Multimedia)
# OpenCV's version file rejects any other major version, so the minimum is checked here.
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs video)
if(OpenCV_VERSION VERSION_LESS 4.5)
  message(FATAL_ERROR "OpenCV 4.5 or newer is needed; found ${OpenCV_VERSION}")
elseif(OpenCV_VERSION VERSION_LESS 5)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs video calib3d features2d)
else()
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs video geometry features)
endif()
find_package(PkgConfig REQUIRED)
pkg_check_modules(AV REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswscale libswresample)
add_library(av INTERFACE)
if(WIN32)
  # Some Windows packages also list FFmpeg's own dependencies, which a shared build does not need.
  target_include_directories(av INTERFACE ${AV_INCLUDE_DIRS})
  foreach(l avformat avcodec avutil swscale swresample)
    find_library(AV_${l} ${l} HINTS ${AV_LIBRARY_DIRS} REQUIRED)
    target_link_libraries(av INTERFACE ${AV_${l}})
  endforeach()
else()
  target_link_libraries(av INTERFACE PkgConfig::AV)
endif()
include(cmake/OnnxRuntime.cmake)

file(GLOB CORE_SRC CONFIGURE_DEPENDS
  src/core/*.[ch]pp src/core/*.h src/media/*.[ch]pp src/media/*.h src/mask/*.cpp src/mask/*.h
  src/ai/*.cpp src/ai/*.h src/track/*.cpp src/track/*.h src/project/*.cpp src/project/*.h
  src/export/*.cpp src/export/*.h)
add_library(roto_core STATIC ${CORE_SRC})
target_include_directories(roto_core PUBLIC src)
target_link_libraries(roto_core PUBLIC Qt6::Core Qt6::Gui Qt6::Widgets ${OpenCV_LIBS} av onnxruntime_ext)

file(GLOB UI_SRC CONFIGURE_DEPENDS src/ui/*.cpp src/ui/*.h)
add_library(roto_ui STATIC ${UI_SRC})
qt_add_resources(roto_ui icons PREFIX / BASE src/ui FILES src/ui/icons/check.svg src/ui/icons/down.svg)
target_link_libraries(roto_ui PUBLIC roto_core Qt6::OpenGL Qt6::OpenGLWidgets Qt6::Svg Qt6::Multimedia)

qt_add_executable(rotoforge src/app/main.cpp)
target_link_libraries(rotoforge PRIVATE roto_ui)
target_compile_definitions(rotoforge PRIVATE ROTO_VERSION="${PROJECT_VERSION}")
qt_add_resources(rotoforge icon PREFIX / BASE packaging FILES packaging/icon.png)
set_target_properties(rotoforge PROPERTIES WIN32_EXECUTABLE ON MACOSX_BUNDLE ON
  MACOSX_BUNDLE_BUNDLE_NAME RotoForge MACOSX_BUNDLE_GUI_IDENTIFIER io.github.vemonias.rotoforge
  MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION} MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION}
  MACOSX_BUNDLE_ICON_FILE icon.icns)
if(WIN32)
  enable_language(RC)
  target_sources(rotoforge PRIVATE packaging/windows.rc)
  add_custom_command(TARGET rotoforge POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${ORT_RUNTIME_FILES} $<TARGET_FILE_DIR:rotoforge>)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Qt6 REQUIRED COMPONENTS Test)
  add_executable(bench EXCLUDE_FROM_ALL tests/bench.cpp)
  target_link_libraries(bench PRIVATE roto_ui)
  foreach(t core media ai ui)
    add_executable(test_${t} tests/test_${t}.cpp)
    target_link_libraries(test_${t} PRIVATE roto_ui Qt6::Test)
    target_compile_definitions(test_${t} PRIVATE ROTO_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME ${t} COMMAND test_${t})
    if(NOT t STREQUAL "ui")  # the viewer needs a display with OpenGL
      set_tests_properties(${t} PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
    endif()
  endforeach()
endif()
