# Locates ONNX Runtime, or downloads the official NuGet package.
#   -DONNXRUNTIME_ROOT=<dir>      use an unpacked release (include/ + lib/)
#   -DROTO_ORT_FLAVOR=cpu|cuda|directml
set(ONNXRUNTIME_ROOT "" CACHE PATH "Unpacked ONNX Runtime release")
set(ROTO_ORT_FLAVOR "cpu" CACHE STRING "ONNX Runtime package to download: cpu, cuda, directml")
if(ROTO_ORT_FLAVOR STREQUAL "directml")
  set(_version 1.24.4)  # the last one Microsoft published for DirectML
else()
  set(_version 1.32.0)
endif()
set(ROTO_ORT_VERSION "${_version}" CACHE STRING "ONNX Runtime version to download")

add_library(onnxruntime_ext SHARED IMPORTED GLOBAL)
if(ONNXRUNTIME_ROOT)
  set(_inc "${ONNXRUNTIME_ROOT}/include")
  set(_lib "${ONNXRUNTIME_ROOT}/lib")
else()
  include(FetchContent)
  if(ROTO_ORT_FLAVOR STREQUAL "cuda")
    if(WIN32)
      set(_pkg microsoft.ml.onnxruntime.gpu.windows)
    else()
      set(_pkg microsoft.ml.onnxruntime.gpu.linux)
    endif()
  elseif(ROTO_ORT_FLAVOR STREQUAL "directml")
    set(_pkg microsoft.ml.onnxruntime.directml)
  else()
    set(_pkg microsoft.ml.onnxruntime)
  endif()
  FetchContent_Declare(ort URL
    "https://api.nuget.org/v3-flatcontainer/${_pkg}/${ROTO_ORT_VERSION}/${_pkg}.${ROTO_ORT_VERSION}.nupkg"
    DOWNLOAD_NAME ort.zip)
  FetchContent_MakeAvailable(ort)
  file(GLOB_RECURSE _hdr "${ort_SOURCE_DIR}/*/onnxruntime_cxx_api.h")
  if(NOT _hdr)
    # The GPU packages ship no headers; take them from the CPU package.
    FetchContent_Declare(ort_hdr URL
      "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ROTO_ORT_VERSION}/microsoft.ml.onnxruntime.${ROTO_ORT_VERSION}.nupkg"
      DOWNLOAD_NAME ort_hdr.zip)
    FetchContent_MakeAvailable(ort_hdr)
    file(GLOB_RECURSE _hdr "${ort_hdr_SOURCE_DIR}/*/onnxruntime_cxx_api.h")
  endif()
  list(GET _hdr 0 _hdr0)
  get_filename_component(_inc "${_hdr0}" DIRECTORY)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
    set(_arch arm64)
  else()
    set(_arch x64)
  endif()
  if(WIN32)
    set(_rid win-${_arch})
  elseif(APPLE)
    set(_rid osx-${_arch})
  else()
    set(_rid linux-${_arch})
  endif()
  set(_lib "${ort_SOURCE_DIR}/runtimes/${_rid}/native")
endif()

target_include_directories(onnxruntime_ext INTERFACE "${_inc}")
if(WIN32)
  set_target_properties(onnxruntime_ext PROPERTIES
    IMPORTED_IMPLIB "${_lib}/onnxruntime.lib" IMPORTED_LOCATION "${_lib}/onnxruntime.dll")
elseif(APPLE)
  # The library's install name is libonnxruntime.1.dylib; the package only holds the unversioned file.
  if(NOT EXISTS "${_lib}/libonnxruntime.1.dylib")
    file(CREATE_LINK "libonnxruntime.dylib" "${_lib}/libonnxruntime.1.dylib" SYMBOLIC)
  endif()
  set_target_properties(onnxruntime_ext PROPERTIES IMPORTED_LOCATION "${_lib}/libonnxruntime.dylib")
else()
  # The library's SONAME is libonnxruntime.so.1; the package only holds the unversioned file.
  if(NOT EXISTS "${_lib}/libonnxruntime.so.1")
    file(CREATE_LINK "libonnxruntime.so" "${_lib}/libonnxruntime.so.1" SYMBOLIC)
  endif()
  set_target_properties(onnxruntime_ext PROPERTIES IMPORTED_LOCATION "${_lib}/libonnxruntime.so"
    IMPORTED_SONAME libonnxruntime.so.1)
endif()
file(GLOB ORT_RUNTIME_FILES "${_lib}/*.dll" "${_lib}/*.so*" "${_lib}/*.dylib")
if(WIN32 AND ROTO_ORT_FLAVOR STREQUAL "directml" AND NOT ONNXRUNTIME_ROOT)
  # The DirectML that comes with Windows is often too old for ONNX Runtime, so the app brings this one.
  FetchContent_Declare(directml URL
    "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg"
    DOWNLOAD_NAME directml.zip)
  FetchContent_MakeAvailable(directml)
  set(_dml "${directml_SOURCE_DIR}/bin/${_arch}-win")
  list(APPEND ORT_RUNTIME_FILES "${_dml}/DirectML.dll")
  target_compile_definitions(onnxruntime_ext INTERFACE ROTO_DIRECTML)
  target_include_directories(onnxruntime_ext BEFORE INTERFACE "${directml_SOURCE_DIR}/include")
  target_link_libraries(onnxruntime_ext INTERFACE "${_dml}/DirectML.lib" d3d12 dxgi delayimp)
  target_link_options(onnxruntime_ext INTERFACE /DELAYLOAD:onnxruntime.dll)  # see src/ai/Cuda.cpp
endif()
