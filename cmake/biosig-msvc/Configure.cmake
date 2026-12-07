# Included in the staged BioSig project, after the compiler is known.
find_program(GAWK NAMES gawk awk
  PATHS "C:/Program Files/Git/usr/bin" "C:/msys64/usr/bin" "C:/msys32/usr/bin"
  REQUIRED NO_CMAKE_FIND_ROOT_PATH
)

set(_stf_biosig_header "${CMAKE_CURRENT_SOURCE_DIR}/biosig_msvc_compat.h")
configure_file("${CMAKE_CURRENT_LIST_DIR}/biosig_msvc_compat.h" "${_stf_biosig_header}" COPYONLY)
install(FILES "${_stf_biosig_header}" DESTINATION include)
add_compile_options("/FI${_stf_biosig_header}")
add_compile_definitions(STF_BIOSIG_MSVC_BUILD)

function(stf_biosig_configure_msvc_sources source_list)
  set(sources ${${source_list}})
  list(REMOVE_ITEM sources
    t210/sopen_acqbiopac.c t210/sopen_biosigdump_read.c
    t210/sopen_fiff.c t210/sopen_hdf5.c t210/sopen_matio.c
    t210/sopen_nicolet.c t210/sopen_rhd2000_read.c t210/sopen_sqlite.c
  )
  list(APPEND sources "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/unsupported_readers.c")
  # BioSig unit names use UTF-8 literals alongside explicit Latin-1 bytes.
  set_property(SOURCE physicalunits.c APPEND PROPERTY COMPILE_OPTIONS /utf-8)
  if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    if(CMAKE_C_COMPILER_VERSION VERSION_LESS "19.39.33428")
      message(FATAL_ERROR "BioSig requires Visual Studio 2022 17.9 (MSVC 19.39.33428) or newer")
    endif()
    # Visual Studio needs per-source settings for the C files in mixed-language targets.
    set(c_sources ${sources} biosig2.c)
    list(FILTER c_sources INCLUDE REGEX "[.]c$")
    set_property(SOURCE ${c_sources} APPEND PROPERTY COMPILE_OPTIONS /std:clatest)
  endif()
  set(${source_list} "${sources}" PARENT_SCOPE)
endfunction()
