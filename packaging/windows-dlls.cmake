# Copies every DLL the app needs, directly or through another DLL, from the folders on PATH.
cmake_minimum_required(VERSION 3.24)
file(TO_CMAKE_PATH "$ENV{PATH}" path)
set(dirs)
foreach(d ${path})
  if(d MATCHES "/deps/")
    list(APPEND dirs "${d}")
  endif()
endforeach()
file(GLOB_RECURSE plugins "${STAGE}/*/*.dll")
file(GET_RUNTIME_DEPENDENCIES
  EXECUTABLES "${STAGE}/rotoforge.exe" MODULES ${plugins}
  RESOLVED_DEPENDENCIES_VAR found UNRESOLVED_DEPENDENCIES_VAR missing CONFLICTING_DEPENDENCIES_PREFIX clash
  DIRECTORIES ${dirs}
  PRE_EXCLUDE_REGEXES "^api-ms-" "^ext-ms-" "^hvsifiletrust" "^pdmutilities" "^wpaxholder" "^azureattest"
  POST_EXCLUDE_REGEXES "[Ss]ystem32")
foreach(name ${clash_FILENAMES})  # the same library in several places: PATH order decides
  foreach(d ${dirs})
    if(EXISTS "${d}/${name}")
      list(APPEND found "${d}/${name}")
      break()
    endif()
  endforeach()
endforeach()
list(FILTER found EXCLUDE REGEX "/package/")
foreach(f ${found})
  message(STATUS "${f}")
endforeach()
file(COPY ${found} DESTINATION "${STAGE}")
if(missing)
  message(FATAL_ERROR "Not found: ${missing}")
endif()
