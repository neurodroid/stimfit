cmake_minimum_required(VERSION 3.21)

set(STF_VERSION_FILE "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
if(NOT EXISTS "${STF_VERSION_FILE}")
  message(FATAL_ERROR "Missing VERSION file at ${STF_VERSION_FILE}")
endif()

file(READ "${STF_VERSION_FILE}" STF_VERSION_RAW)
string(STRIP "${STF_VERSION_RAW}" STF_VERSION)
if(STF_VERSION STREQUAL "")
  message(FATAL_ERROR "VERSION file is empty")
endif()

project(
  stimfit
  VERSION ${STF_VERSION}
  DESCRIPTION "Stimfit electrophysiology analysis suite"
  LANGUAGES C CXX
)

if(CMAKE_GENERATOR MATCHES "^Visual Studio" AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  # Schedule compilation across projects with a shared MSBuild worker limit.
  foreach(_stf_property IN ITEMS UseMultiToolTask EnforceProcessCountAcrossBuilds)
    if(NOT CMAKE_VS_GLOBALS MATCHES "(^|;)${_stf_property}=")
      list(APPEND CMAKE_VS_GLOBALS "${_stf_property}=true")
    endif()
  endforeach()
  unset(_stf_property)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(GNUInstallDirs)
include(CTest)

include(StimfitOptions)
include(StimfitDependencies)
include(StimfitToolchain)
include(StimfitMacOS)
include(StimfitMigration)

set(STF_COMPONENT_CORE "core")
set(STF_COMPONENT_PYTHON "python")
set(STF_COMPONENT_TESTS "tests")

if(WIN32)
  set(STF_RUNTIME_DEPENDENCY_DIRS
    "${CMAKE_BINARY_DIR}/src/stimfit/$<CONFIG>"
    "${CMAKE_BINARY_DIR}/src/libstfio/$<CONFIG>"
    "${CMAKE_BINARY_DIR}/src/libstfnum/$<CONFIG>"
    "$ENV{SystemRoot}/System32"
  )
  if(DEFINED STF_BIOSIG_RUNTIME_DIR AND EXISTS "${STF_BIOSIG_RUNTIME_DIR}")
    list(APPEND STF_RUNTIME_DEPENDENCY_DIRS "${STF_BIOSIG_RUNTIME_DIR}")
  elseif(DEFINED BIOSIG_LIBRARY AND EXISTS "${BIOSIG_LIBRARY}")
    get_filename_component(_stf_biosig_lib_dir "${BIOSIG_LIBRARY}" DIRECTORY)
    list(APPEND STF_RUNTIME_DEPENDENCY_DIRS "${_stf_biosig_lib_dir}")
    unset(_stf_biosig_lib_dir)
  endif()
  if(DEFINED STF_BIOSIG_ICONV_RUNTIME_DIRS)
    list(APPEND STF_RUNTIME_DEPENDENCY_DIRS ${STF_BIOSIG_ICONV_RUNTIME_DIRS})
  endif()
  if(DEFINED wxWidgets_LIB_DIR AND NOT "${wxWidgets_LIB_DIR}" STREQUAL "")
    file(TO_CMAKE_PATH "${wxWidgets_LIB_DIR}" _stf_wx_lib_dir)
    list(APPEND STF_RUNTIME_DEPENDENCY_DIRS "${_stf_wx_lib_dir}")
    get_filename_component(_stf_wx_lib_parent "${_stf_wx_lib_dir}" DIRECTORY)
    if(EXISTS "${_stf_wx_lib_parent}/bin")
      list(APPEND STF_RUNTIME_DEPENDENCY_DIRS "${_stf_wx_lib_parent}/bin")
    endif()
    if(EXISTS "${_stf_wx_lib_parent}/tools/wxwidgets")
      list(APPEND STF_RUNTIME_DEPENDENCY_DIRS "${_stf_wx_lib_parent}/tools/wxwidgets")
    endif()
    unset(_stf_wx_lib_dir)
    unset(_stf_wx_lib_parent)
  endif()
  if(MSVC)
    file(GLOB STF_MSVC_REDIST_DIRS
      "C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Redist/MSVC/*/x64/Microsoft.VC143.CRT"
    )
    list(APPEND STF_RUNTIME_DEPENDENCY_DIRS ${STF_MSVC_REDIST_DIRS})
  endif()

  if(STF_ENABLE_PYTHON)
    if(DEFINED Python3_RUNTIME_LIBRARY_DIRS)
      list(APPEND STF_RUNTIME_DEPENDENCY_DIRS ${Python3_RUNTIME_LIBRARY_DIRS})
    endif()
    if(DEFINED Python3_LIBRARY_DIRS)
      list(APPEND STF_RUNTIME_DEPENDENCY_DIRS ${Python3_LIBRARY_DIRS})
    endif()
  endif()

  set(STF_INSTALL_RUNTIME_DEPENDENCY_ARGS
    RUNTIME_DEPENDENCIES
      DIRECTORIES
        ${STF_RUNTIME_DEPENDENCY_DIRS}
      # Exclude well-known system runtime DLL families.
      PRE_EXCLUDE_REGEXES
        "api-ms-.*"
        "ext-ms-.*"
        ".*[/\\]Windows[/\\].*"
      POST_EXCLUDE_REGEXES
        ".*[/\\]system32[/\\].*"
        ".*[/\\]SysWOW64[/\\].*"
  )
else()
  set(STF_INSTALL_RUNTIME_DEPENDENCY_ARGS)
endif()

if(UNIX AND NOT APPLE AND NOT STF_BUILD_MODULE)
  if(STF_BUILD_DEBIAN)
    set(STF_LINUX_INSTALL_RPATH "/usr/lib/stimfit")
  else()
    set(STF_LINUX_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}/stimfit")
  endif()

  set(CMAKE_INSTALL_RPATH "${STF_LINUX_INSTALL_RPATH}")
  set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)
endif()

set(STF_CONFIG_HEADER_TEMPLATE "${CMAKE_SOURCE_DIR}/stfconf.h.in")
if(NOT EXISTS "${STF_CONFIG_HEADER_TEMPLATE}")
  message(FATAL_ERROR "Could not find stfconf.h.in in ${CMAKE_SOURCE_DIR}")
endif()
configure_file("${STF_CONFIG_HEADER_TEMPLATE}" stfconf.h)
unset(STF_CONFIG_HEADER_TEMPLATE)
if(APPLE AND STF_MACOS_APP_BUNDLE)
  set(PACKAGE_VERSION "${PROJECT_VERSION}")
  configure_file(
    ${CMAKE_SOURCE_DIR}/dist/macosx/stimfit.plist.in
    ${CMAKE_CURRENT_BINARY_DIR}/stimfit.Info.plist
    @ONLY
  )
endif()

stf_print_configuration_summary()

add_subdirectory(src)

if(NOT STF_BUILD_MODULE)
  if(WIN32)
    add_executable(stimfit WIN32 src/stimfit/gui/main.cpp)
  elseif(APPLE AND STF_MACOS_APP_BUNDLE)
    add_executable(stimfit MACOSX_BUNDLE src/stimfit/gui/main.cpp)
  else()
    add_executable(stimfit src/stimfit/gui/main.cpp)
  endif()

  if(STF_ENABLE_PYTHON)
    # The embedded shell loads this module at runtime, so linking stimfit does
    # not create a dependency. Target-only builds must still produce _stf and
    # the SWIG-generated stf.py before the application can be installed.
    add_dependencies(stimfit pystf)

    # Both stimfit and _stf link these archives. If the executable exports
    # their globals (as on s390x), both copies initialize and destroy the
    # same objects, including wx event tables and class registration data.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT BUILD_SHARED_LIBS)
      foreach(_stf_lib IN ITEMS stimfit_core stfnum stfio stfio_containers)
        target_link_options(stimfit PRIVATE "LINKER:--exclude-libs,$<TARGET_FILE_NAME:${_stf_lib}>")
      endforeach()
    endif()
  endif()

  if(APPLE AND STF_MACOS_APP_BUNDLE)
    set_target_properties(stimfit PROPERTIES
      MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_BINARY_DIR}/stimfit.Info.plist"
      MACOSX_BUNDLE_ICON_FILE "stimfit.icns"
    )
    target_sources(stimfit PRIVATE ${CMAKE_SOURCE_DIR}/dist/macosx/stimfit.icns)
    set_source_files_properties(${CMAKE_SOURCE_DIR}/dist/macosx/stimfit.icns PROPERTIES
      MACOSX_PACKAGE_LOCATION "Resources"
    )

    file(GLOB_RECURSE _stf_macos_toolbar_assets CONFIGURE_DEPENDS
      "${CMAKE_SOURCE_DIR}/src/stimfit/res/toolbar/*.png"
      "${CMAKE_SOURCE_DIR}/src/stimfit/res/toolbar/*.svg"
    )
    if(_stf_macos_toolbar_assets)
      target_sources(stimfit PRIVATE ${_stf_macos_toolbar_assets})
      foreach(_stf_toolbar_asset IN LISTS _stf_macos_toolbar_assets)
        file(RELATIVE_PATH _stf_toolbar_rel_dir
          "${CMAKE_SOURCE_DIR}/src/stimfit/res/toolbar"
          "${_stf_toolbar_asset}"
        )
        get_filename_component(_stf_toolbar_rel_dir "${_stf_toolbar_rel_dir}" DIRECTORY)

        set(_stf_toolbar_package_location "Resources/toolbar")
        if(NOT _stf_toolbar_rel_dir STREQUAL "")
          string(APPEND _stf_toolbar_package_location "/${_stf_toolbar_rel_dir}")
        endif()

        set_source_files_properties("${_stf_toolbar_asset}" PROPERTIES
          MACOSX_PACKAGE_LOCATION "${_stf_toolbar_package_location}"
        )
      endforeach()
      unset(_stf_toolbar_asset)
      unset(_stf_toolbar_rel_dir)
      unset(_stf_toolbar_package_location)
    endif()
    unset(_stf_macos_toolbar_assets)
  endif()
  target_link_libraries(
    stimfit
    PRIVATE
      stimfit_config
      stimfit_core
      stfio
      stfnum
      stimfit::wx
      stimfit::fftw3
      stimfit::lapack
  )
  stf_apply_macos_runtime_policy(stimfit)
  if(APPLE AND STF_MACOS_APP_BUNDLE)
    install(
      TARGETS stimfit
      BUNDLE DESTINATION .
      COMPONENT ${STF_COMPONENT_CORE}
    )
  else()
    install(
      TARGETS stimfit
      ${STF_INSTALL_RUNTIME_DEPENDENCY_ARGS}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
      COMPONENT ${STF_COMPONENT_CORE}
    )
  endif()

  if(UNIX AND NOT APPLE)
    if(EXISTS "${CMAKE_SOURCE_DIR}/debian/stimfit.desktop")
      install(
        FILES "${CMAKE_SOURCE_DIR}/debian/stimfit.desktop"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/applications"
        COMPONENT ${STF_COMPONENT_CORE}
      )
    endif()

    foreach(_stf_icon_size 16 32 48 128 256 512)
      set(_stf_icon_src "${CMAKE_SOURCE_DIR}/src/stimfit/res/stimfit_${_stf_icon_size}.png")
      if(EXISTS "${_stf_icon_src}")
        install(
          FILES "${_stf_icon_src}"
          DESTINATION "${CMAKE_INSTALL_DATADIR}/icons/hicolor/${_stf_icon_size}x${_stf_icon_size}/apps"
          RENAME "stimfit.png"
          COMPONENT ${STF_COMPONENT_CORE}
        )
      endif()
      unset(_stf_icon_src)
    endforeach()
    unset(_stf_icon_size)
  endif()

  # App bundles carry their resources above. All other installs, including
  # Windows and non-bundle macOS builds, need both themes next to the runtime.
  if(NOT (APPLE AND STF_MACOS_APP_BUNDLE))
    install(
      DIRECTORY "${CMAKE_SOURCE_DIR}/src/stimfit/res/toolbar/"
      DESTINATION "${CMAKE_INSTALL_DATADIR}/stimfit/toolbar"
      COMPONENT ${STF_COMPONENT_CORE}
    )
  endif()

  if(WIN32 AND DEFINED wxWidgets_LIB_DIR AND EXISTS "${wxWidgets_LIB_DIR}")
    file(TO_CMAKE_PATH "${wxWidgets_LIB_DIR}" _stf_wx_lib_dir_install)
    install(
      DIRECTORY "${_stf_wx_lib_dir_install}/"
      DESTINATION ${CMAKE_INSTALL_BINDIR}
      COMPONENT ${STF_COMPONENT_CORE}
      FILES_MATCHING
        PATTERN "wx*.dll"
    )
    # vcpkg places wx DLLs in <prefix>/bin and <prefix>/tools/wxwidgets, not lib/.
    get_filename_component(_stf_wx_install_parent "${_stf_wx_lib_dir_install}" DIRECTORY)
    if(EXISTS "${_stf_wx_install_parent}/bin")
      install(
        DIRECTORY "${_stf_wx_install_parent}/bin/"
        DESTINATION ${CMAKE_INSTALL_BINDIR}
        COMPONENT ${STF_COMPONENT_CORE}
        FILES_MATCHING
          PATTERN "wx*.dll"
      )
    endif()
    if(EXISTS "${_stf_wx_install_parent}/tools/wxwidgets")
      install(
        DIRECTORY "${_stf_wx_install_parent}/tools/wxwidgets/"
        DESTINATION ${CMAKE_INSTALL_BINDIR}
        COMPONENT ${STF_COMPONENT_CORE}
        FILES_MATCHING
          PATTERN "wx*.dll"
      )
    endif()
    unset(_stf_wx_lib_dir_install)
    unset(_stf_wx_install_parent)
  endif()

  if(WIN32 AND DEFINED STF_HDF5_PREFIX)
    file(TO_CMAKE_PATH "${STF_HDF5_PREFIX}" _stf_hdf5_prefix_install)
    if(EXISTS "${_stf_hdf5_prefix_install}/bin")
      install(
        DIRECTORY "${_stf_hdf5_prefix_install}/bin/"
        DESTINATION ${CMAKE_INSTALL_BINDIR}
        COMPONENT ${STF_COMPONENT_CORE}
        FILES_MATCHING
          PATTERN "hdf*.dll"
          PATTERN "szip.dll"    # HDF5 Szip filter codec
          PATTERN "aec.dll"     # libaec (Adaptive Entropy Coding, Szip replacement)
      )
    endif()
    if(EXISTS "${_stf_hdf5_prefix_install}/lib")
      install(
        DIRECTORY "${_stf_hdf5_prefix_install}/lib/"
        DESTINATION ${CMAKE_INSTALL_BINDIR}
        COMPONENT ${STF_COMPONENT_CORE}
        FILES_MATCHING
          PATTERN "hdf*.dll"
          PATTERN "szip.dll"
          PATTERN "aec.dll"
      )
    endif()
    unset(_stf_hdf5_prefix_install)
  endif()

  # ZLIB_LIBRARY_RELEASE is a CMake cache variable populated by find_package(ZLIB)
  # from any subdirectory; ZLIB_LIBRARIES is a local variable that doesn't
  # propagate to the parent scope, so we use the cache variable instead.
  if(WIN32 AND DEFINED ZLIB_LIBRARY_RELEASE AND EXISTS "${ZLIB_LIBRARY_RELEASE}")
    get_filename_component(_stf_zlib_lib_dir "${ZLIB_LIBRARY_RELEASE}" DIRECTORY)
    get_filename_component(_stf_zlib_prefix "${_stf_zlib_lib_dir}" DIRECTORY)
    foreach(_stf_zlib_search_dir IN ITEMS "${_stf_zlib_lib_dir}" "${_stf_zlib_prefix}/bin")
      if(EXISTS "${_stf_zlib_search_dir}")
        install(
          DIRECTORY "${_stf_zlib_search_dir}/"
          DESTINATION ${CMAKE_INSTALL_BINDIR}
          COMPONENT ${STF_COMPONENT_CORE}
          FILES_MATCHING
            PATTERN "zlib*.dll"
            PATTERN "zlib1.dll"
        )
      endif()
    endforeach()
    unset(_stf_zlib_search_dir)
    unset(_stf_zlib_lib_dir)
    unset(_stf_zlib_prefix)
  endif()

  if(WIN32 AND DEFINED FFTW3_LIBRARY AND EXISTS "${FFTW3_LIBRARY}")
    get_filename_component(_fftw3_lib_dir "${FFTW3_LIBRARY}" DIRECTORY)
    get_filename_component(_fftw3_prefix "${_fftw3_lib_dir}" DIRECTORY)
    # Search both the lib dir (legacy layouts) and the sibling bin dir (vcpkg layout).
    foreach(_fftw3_search_dir IN ITEMS "${_fftw3_lib_dir}" "${_fftw3_prefix}/bin")
      if(EXISTS "${_fftw3_search_dir}")
        install(
          DIRECTORY "${_fftw3_search_dir}/"
          DESTINATION ${CMAKE_INSTALL_BINDIR}
          COMPONENT ${STF_COMPONENT_CORE}
          FILES_MATCHING
            PATTERN "libfftw3*.dll"
            PATTERN "fftw3*.dll"
        )
      endif()
    endforeach()
    unset(_fftw3_lib_dir)
    unset(_fftw3_prefix)
    unset(_fftw3_search_dir)
  endif()

  # biosig2.dll is produced by the patched-biosig ExternalProject, so
  # STF_BIOSIG_RUNTIME_DIR may not exist yet at configure time on a fresh build.
  # Drop the EXISTS guard here; cmake --install runs after the build step and
  # the directory will be present by then.  install(DIRECTORY ...) silently
  # skips non-existent source directories, so this is safe.
  if(WIN32 AND DEFINED STF_BIOSIG_RUNTIME_DIR)
    install(
      DIRECTORY "${STF_BIOSIG_RUNTIME_DIR}/"
      DESTINATION ${CMAKE_INSTALL_BINDIR}
      COMPONENT ${STF_COMPONENT_CORE}
      FILES_MATCHING
        PATTERN "biosig*.dll"
    )
  elseif(WIN32 AND DEFINED BIOSIG_LIBRARY AND EXISTS "${BIOSIG_LIBRARY}")
    get_filename_component(_biosig_lib_dir "${BIOSIG_LIBRARY}" DIRECTORY)
    install(
      DIRECTORY "${_biosig_lib_dir}/"
      DESTINATION ${CMAKE_INSTALL_BINDIR}
      COMPONENT ${STF_COMPONENT_CORE}
      FILES_MATCHING
        PATTERN "biosig*.dll"
    )
    unset(_biosig_lib_dir)
  endif()

  if(WIN32)
    if(TARGET biosigshared)
      install(FILES $<TARGET_FILE:biosigshared> DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT ${STF_COMPONENT_CORE})
    endif()
    if(TARGET biosig2shared)
      install(FILES $<TARGET_FILE:biosig2shared> DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT ${STF_COMPONENT_CORE})
    endif()
  endif()

  if(WIN32 AND DEFINED STF_BIOSIG_ICONV_RUNTIME_DIRS)
    foreach(_stf_iconv_runtime_dir IN LISTS STF_BIOSIG_ICONV_RUNTIME_DIRS)
      install(
        DIRECTORY "${_stf_iconv_runtime_dir}/"
        DESTINATION ${CMAKE_INSTALL_BINDIR}
        COMPONENT ${STF_COMPONENT_CORE}
        FILES_MATCHING
          PATTERN "*iconv*.dll"
          PATTERN "*charset*.dll"
      )
    endforeach()
    unset(_stf_iconv_runtime_dir)
  endif()

  if(WIN32 AND DEFINED STF_MSVC_REDIST_DIRS)
    foreach(_stf_msvc_redist_dir IN LISTS STF_MSVC_REDIST_DIRS)
      if(EXISTS "${_stf_msvc_redist_dir}")
        install(
          DIRECTORY "${_stf_msvc_redist_dir}/"
          DESTINATION ${CMAKE_INSTALL_BINDIR}
          COMPONENT ${STF_COMPONENT_CORE}
          FILES_MATCHING
            PATTERN "msvcp*.dll"
            PATTERN "vcruntime*.dll"
            PATTERN "concrt*.dll"
        )
      endif()
    endforeach()
    unset(_stf_msvc_redist_dir)
  endif()

  if(WIN32 AND STF_ENABLE_PYTHON)
    if(STF_WINDOWS_COPY_PYTHON_RUNTIME)
      if(DEFINED STF_PYTHON_RUNTIME_DLL AND EXISTS "${STF_PYTHON_RUNTIME_DLL}")
        install(FILES "${STF_PYTHON_RUNTIME_DLL}" DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT ${STF_COMPONENT_PYTHON})
      else()
        message(WARNING "STF_WINDOWS_COPY_PYTHON_RUNTIME is ON but STF_PYTHON_RUNTIME_DLL was not found.")
      endif()
    endif()

    if(STF_WINDOWS_COPY_PYTHON_STDLIB)
      if(DEFINED STF_PYTHON_STDLIB AND EXISTS "${STF_PYTHON_STDLIB}")
        if(STF_WINDOWS_PYTHON_FULL_REFRESH)
          install(
            DIRECTORY "${STF_PYTHON_STDLIB}/"
            DESTINATION "${CMAKE_INSTALL_BINDIR}/Lib"
            COMPONENT ${STF_COMPONENT_PYTHON}
            PATTERN "site-packages" EXCLUDE
            PATTERN "dist-packages" EXCLUDE
            PATTERN "__pycache__" EXCLUDE
          )
        else()
          set(_stf_stdlib_signature "${STF_PYTHON_STDLIB}")
          string(CONCAT _stf_stdlib_install_code
              "set(_stf_src \"${STF_PYTHON_STDLIB}\")\n"
              "set(_stf_dst \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}/Lib\")\n"
              "set(_stf_marker \"${CMAKE_INSTALL_BINDIR}/.stf-python-stdlib-signature\")\n"
              "set(_stf_marker_abs \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/\${_stf_marker}\")\n"
              "set(_stf_sig \"${_stf_stdlib_signature}\")\n"
              "set(_stf_needs_copy TRUE)\n"
              "if(EXISTS \"\${_stf_marker_abs}\" AND EXISTS \"\${_stf_dst}\")\n"
              "  file(READ \"\${_stf_marker_abs}\" _stf_prev_sig)\n"
              "  string(STRIP \"\${_stf_prev_sig}\" _stf_prev_sig)\n"
              "  if(_stf_prev_sig STREQUAL _stf_sig)\n"
              "    set(_stf_needs_copy FALSE)\n"
              "  endif()\n"
              "endif()\n"
              "if(_stf_needs_copy)\n"
              "  message(STATUS \"Refreshing embedded Python stdlib (fast mode).\")\n"
              "  file(MAKE_DIRECTORY \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}\")\n"
              "  file(REMOVE_RECURSE \"\${_stf_dst}\")\n"
              "  file(COPY \"\${_stf_src}/\" DESTINATION \"\${_stf_dst}\" PATTERN \"site-packages\" EXCLUDE PATTERN \"dist-packages\" EXCLUDE PATTERN \"__pycache__\" EXCLUDE)\n"
              "  file(REMOVE_RECURSE \"\${_stf_dst}/site-packages\" \"\${_stf_dst}/dist-packages\" \"\${_stf_dst}/__pycache__\")\n"
              "  file(WRITE \"\${_stf_marker_abs}\" \"\${_stf_sig}\")\n"
              "else()\n"
              "  message(STATUS \"Skipping embedded Python stdlib refresh (signature unchanged).\")\n"
              "endif()"
          )
          install(CODE "${_stf_stdlib_install_code}" COMPONENT ${STF_COMPONENT_PYTHON})
          unset(_stf_stdlib_install_code)
          unset(_stf_stdlib_signature)
        endif()
      else()
        message(WARNING "STF_WINDOWS_COPY_PYTHON_STDLIB is ON but STF_PYTHON_STDLIB was not found.")
      endif()
    endif()

    if(STF_WINDOWS_COPY_PYTHON_DLLS)
      if(DEFINED STF_PYTHON_DLLS_DIR AND EXISTS "${STF_PYTHON_DLLS_DIR}")
        install(
          DIRECTORY "${STF_PYTHON_DLLS_DIR}/"
          DESTINATION "${CMAKE_INSTALL_BINDIR}/DLLs"
          COMPONENT ${STF_COMPONENT_PYTHON}
          FILES_MATCHING
            PATTERN "*.pyd"
            PATTERN "*.dll"
        )
      endif()
    endif()

    if(STF_WINDOWS_COPY_PYTHON_SITE_PACKAGES)
      set(_stf_site_packages_root "${CMAKE_INSTALL_BINDIR}/stf-site-packages")
      include(StimfitPythonPackages)
      stf_collect_python_package_sources(_stf_site_copy_sources
        PACKAGES ${STF_WINDOWS_PYTHON_SITE_PACKAGES}
        ROOTS "${STF_PYTHON_PURELIB}" "${STF_PYTHON_PLATLIB}" ${STF_WINDOWS_PYTHON_EXTRA_PATHS})
      if(STF_WINDOWS_PYTHON_FULL_REFRESH)
        foreach(_stf_source IN LISTS _stf_site_copy_sources)
          if(IS_DIRECTORY "${_stf_source}")
            install(DIRECTORY "${_stf_source}" DESTINATION "${_stf_site_packages_root}" COMPONENT ${STF_COMPONENT_PYTHON})
          else()
            install(FILES "${_stf_source}" DESTINATION "${_stf_site_packages_root}" COMPONENT ${STF_COMPONENT_PYTHON})
          endif()
        endforeach()
        unset(_stf_source)
      endif()

      if(DEFINED STF_PYTHON_PURELIB AND EXISTS "${STF_PYTHON_PURELIB}/site.py")
        if(STF_WINDOWS_PYTHON_FULL_REFRESH)
          install(FILES "${STF_PYTHON_PURELIB}/site.py" DESTINATION "${_stf_site_packages_root}" COMPONENT ${STF_COMPONENT_PYTHON})
        else()
          list(APPEND _stf_site_copy_sources "${STF_PYTHON_PURELIB}/site.py")
        endif()
      endif()

      if(NOT STF_WINDOWS_PYTHON_FULL_REFRESH)
        list(REMOVE_DUPLICATES _stf_site_copy_sources)
        set(_stf_site_signature "${STF_PYTHON_PURELIB}|${STF_PYTHON_PLATLIB}|${STF_WINDOWS_PYTHON_EXTRA_PATHS}|${STF_WINDOWS_PYTHON_SITE_PACKAGES}|${_stf_site_copy_sources}")
        string(CONCAT _stf_site_install_code
            "set(_stf_sources \"${_stf_site_copy_sources}\")\n"
            "set(_stf_dst \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${_stf_site_packages_root}\")\n"
            "set(_stf_marker \"${CMAKE_INSTALL_BINDIR}/.stf-site-packages-signature\")\n"
            "set(_stf_marker_abs \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/\${_stf_marker}\")\n"
            "set(_stf_sig \"${_stf_site_signature}\")\n"
            "set(_stf_needs_copy TRUE)\n"
            "if(EXISTS \"\${_stf_marker_abs}\" AND EXISTS \"\${_stf_dst}\")\n"
            "  file(READ \"\${_stf_marker_abs}\" _stf_prev_sig)\n"
            "  string(STRIP \"\${_stf_prev_sig}\" _stf_prev_sig)\n"
            "  if(_stf_prev_sig STREQUAL _stf_sig)\n"
            "    set(_stf_needs_copy FALSE)\n"
            "  endif()\n"
            "endif()\n"
            "if(_stf_needs_copy)\n"
            "  message(STATUS \"Refreshing embedded Python site-packages (fast mode).\")\n"
            "  file(MAKE_DIRECTORY \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}\")\n"
            "  file(MAKE_DIRECTORY \"\${_stf_dst}\")\n"
            "  foreach(_stf_src IN LISTS _stf_sources)\n"
            "    get_filename_component(_stf_item_name \"\${_stf_src}\" NAME)\n"
            "    file(REMOVE_RECURSE \"\${_stf_dst}/\${_stf_item_name}\")\n"
            "    file(COPY \"\${_stf_src}\" DESTINATION \"\${_stf_dst}\")\n"
            "  endforeach()\n"
            "  file(WRITE \"\${_stf_marker_abs}\" \"\${_stf_sig}\")\n"
            "else()\n"
            "  message(STATUS \"Skipping embedded Python site-packages refresh (signature unchanged).\")\n"
            "endif()"
        )
        install(CODE "${_stf_site_install_code}" COMPONENT ${STF_COMPONENT_PYTHON})
        unset(_stf_site_install_code)
        unset(_stf_site_signature)
      endif()

      unset(_stf_site_copy_sources)
      unset(_stf_site_packages_root)
    endif()
  endif()

  if(WIN32)
    # Derive DLL search dirs from the resolved LAPACK/BLAS library paths.
    # FindLAPACK resolves to the vcpkg lib/ dir; the actual DLLs live in the
    # sibling bin/ dir (vcpkg layout) or in the same dir (MinGW/MSYS layout).
    set(_stf_lapack_lib_candidates)
    if(DEFINED LAPACK_LIBRARIES)
      list(APPEND _stf_lapack_lib_candidates ${LAPACK_LIBRARIES})
    endif()
    if(DEFINED BLAS_LIBRARIES)
      list(APPEND _stf_lapack_lib_candidates ${BLAS_LIBRARIES})
    endif()
    if(DEFINED OPENBLAS_LIBRARY AND EXISTS "${OPENBLAS_LIBRARY}")
      list(APPEND _stf_lapack_lib_candidates "${OPENBLAS_LIBRARY}")
    endif()
    set(_stf_lapack_runtime_dirs)
    foreach(_stf_lapack_lib IN LISTS _stf_lapack_lib_candidates)
      if(EXISTS "${_stf_lapack_lib}")
        get_filename_component(_stf_lapack_lib_dir "${_stf_lapack_lib}" DIRECTORY)
        list(APPEND _stf_lapack_runtime_dirs "${_stf_lapack_lib_dir}")
        get_filename_component(_stf_lapack_prefix "${_stf_lapack_lib_dir}" DIRECTORY)
        list(APPEND _stf_lapack_runtime_dirs "${_stf_lapack_prefix}/bin")
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _stf_lapack_runtime_dirs)
    unset(_stf_lapack_lib_candidates)
    unset(_stf_lapack_lib)
    unset(_stf_lapack_lib_dir)
    unset(_stf_lapack_prefix)
    foreach(_stf_lapack_dir IN LISTS _stf_lapack_runtime_dirs)
      if(EXISTS "${_stf_lapack_dir}")
        install(
          DIRECTORY "${_stf_lapack_dir}/"
          DESTINATION ${CMAKE_INSTALL_BINDIR}
          COMPONENT ${STF_COMPONENT_CORE}
          FILES_MATCHING
            PATTERN "liblapack*.dll"
            PATTERN "openblas*.dll"
            PATTERN "libgcc_s_seh-1.dll"
            PATTERN "libgfortran-5.dll"
            PATTERN "libquadmath-0.dll"
            PATTERN "libwinpthread-1.dll"
        )
      endif()
    endforeach()
    unset(_stf_lapack_runtime_dirs)
    unset(_stf_lapack_dir)
  endif()

  if(STF_BUILD_TESTS)
    foreach(_stf_toolbar_test IN ITEMS stimfit_toolbar_icons_test stimfit_toolbar_png_test)
      add_executable(${_stf_toolbar_test}
        src/test/toolbaricons.cpp
        src/stimfit/gui/toolbaricons.cpp)
      target_include_directories(${_stf_toolbar_test} PRIVATE src/stimfit/gui)
      target_link_libraries(${_stf_toolbar_test} PRIVATE stimfit_config stimfit::wx)
      stf_apply_macos_runtime_policy(${_stf_toolbar_test})
      add_test(NAME ${_stf_toolbar_test}
        COMMAND ${_stf_toolbar_test}
          "${CMAKE_CURRENT_SOURCE_DIR}/src/stimfit/res/toolbar"
          "${CMAKE_CURRENT_BINARY_DIR}/toolbar-test")
      set_tests_properties(${_stf_toolbar_test} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
    target_compile_definitions(stimfit_toolbar_png_test PRIVATE STF_TOOLBAR_DISABLE_SVG)
    unset(_stf_toolbar_test)

    if(STF_WITH_BIOSIG AND NOT STF_BIOSIG_SELECTED_PROVIDER STREQUAL "SYSTEM")
      add_test(NAME stimfit_biosig_release_test
        COMMAND ${CMAKE_COMMAND}
          "-DSTF_TEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/biosig-release-test"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tests/biosig_release.cmake")
    endif()
    add_test(NAME stimfit_python_packages_test
      COMMAND ${CMAKE_COMMAND}
        "-DSTF_TEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/python-packages-test"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tests/python_packages.cmake")
    # Compile the vendored release with Stimfit's toolchain so GoogleTest uses
    # the same MSVC runtime, C++ standard, and macOS settings as its callers.
    add_library(
      stimfit_gtest_main
      STATIC
      src/test/gtest/src/gtest-all.cc
      src/test/gtest/src/gtest_main.cc
    )
    target_include_directories(
      stimfit_gtest_main
      PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/test/gtest
      PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src/test/gtest/include
    )
    target_compile_features(stimfit_gtest_main PUBLIC cxx_std_17)
    target_link_libraries(
      stimfit_gtest_main
      PUBLIC
        Threads::Threads
        stimfit_config
    )
    stf_apply_macos_runtime_policy(stimfit_gtest_main)

    add_executable(
      stimfit_containers_test
      src/test/section.cpp
      src/test/channel.cpp
      src/test/recording.cpp
    )
    target_link_libraries(
      stimfit_containers_test
      PRIVATE
        stimfit_config
        stimfit_gtest_main
        stfio_containers
    )
    stf_apply_macos_runtime_policy(stimfit_containers_test)
    add_test(NAME stimfit_containers_test COMMAND stimfit_containers_test)
    install(
      TARGETS stimfit_containers_test
      ${STF_INSTALL_RUNTIME_DEPENDENCY_ARGS}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
      COMPONENT ${STF_COMPONENT_TESTS}
    )

    add_executable(stimfit_io_test src/test/abf.cpp)
    target_link_libraries(stimfit_io_test PRIVATE stimfit_config stimfit_gtest_main stfio)
    stf_apply_macos_runtime_policy(stimfit_io_test)
    add_test(NAME stimfit_io_test COMMAND stimfit_io_test)
    install(
      TARGETS stimfit_io_test
      ${STF_INSTALL_RUNTIME_DEPENDENCY_ARGS}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
      COMPONENT ${STF_COMPONENT_TESTS}
    )

    if(STF_BUILD_NUMERIC_TESTS)
      add_executable(
        stimfit_numeric_test
        src/test/fit.cpp
        src/test/measure.cpp
      )
      target_link_libraries(
        stimfit_numeric_test
        PRIVATE
          stimfit_config
          stimfit_gtest_main
          stfnum
      )
      stf_apply_macos_runtime_policy(stimfit_numeric_test)
      add_test(NAME stimfit_numeric_test COMMAND stimfit_numeric_test)
      install(
        TARGETS stimfit_numeric_test
        ${STF_INSTALL_RUNTIME_DEPENDENCY_ARGS}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        COMPONENT ${STF_COMPONENT_TESTS}
      )
    endif()

    set(_stf_test_targets stimfit_gtest_main stimfit_containers_test stimfit_io_test)
    if(TARGET stimfit_numeric_test)
      list(APPEND _stf_test_targets stimfit_numeric_test)
    endif()
    foreach(_stf_test_target IN LISTS _stf_test_targets)
      if(MSVC)
        # /W4 is provided by stimfit_config; clang-cl also accepts /WX.
        # GoogleTest sources contain UTF-8 text; do not depend on the host locale.
        target_compile_options(${_stf_test_target} PRIVATE /utf-8)
        if(STF_TEST_WARNINGS_AS_ERRORS)
          target_compile_options(${_stf_test_target} PRIVATE /WX)
        endif()
      else()
        target_compile_options(${_stf_test_target} PRIVATE -Wextra -Wshadow)
        if(STF_TEST_WARNINGS_AS_ERRORS)
          target_compile_options(${_stf_test_target} PRIVATE -Werror)
        endif()
      endif()
    endforeach()
    unset(_stf_test_target)
    unset(_stf_test_targets)
  endif()
endif()

set(CPACK_PACKAGE_NAME "Stimfit")
set(CPACK_PACKAGE_VENDOR "Stimfit contributors")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Stimfit electrophysiology analysis suite")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_CONTACT "https://github.com/neurodroid/stimfit")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/gpl-2.0.txt")
set(CPACK_PACKAGE_INSTALL_DIRECTORY "Stimfit")
set(CPACK_MONOLITHIC_INSTALL OFF)
set(CPACK_SOURCE_IGNORE_FILES
  "/[.]git/"
  "/[.]git$"
  "/[.]github/"
  "/[.]pytest_cache/"
  "/__pycache__/"
  "/build/"
  "/_CPack_Packages/"
  "~$"
  "/[.]_"
)

if(WIN32)
  set(CPACK_GENERATOR "INNOSETUP;ZIP")
  if(NOT DEFINED CPACK_INNOSETUP_EXECUTABLE)
    set(_stf_iscc_user_raw "$ENV{LOCALAPPDATA}/Programs/Inno Setup 6/ISCC.exe")
    file(TO_CMAKE_PATH "${_stf_iscc_user_raw}" _stf_iscc_user)
    if(EXISTS "${_stf_iscc_user}")
      set(CPACK_INNOSETUP_EXECUTABLE "${_stf_iscc_user}")
    endif()
    unset(_stf_iscc_user_raw)
    unset(_stf_iscc_user)
  endif()
  set(CPACK_INNOSETUP_ARCHITECTURE x64)
  set(CPACK_INNOSETUP_USE_MODERN_WIZARD ON)
  set(CPACK_INNOSETUP_ALLOW_NO_ICONS ON)
  set(CPACK_INNOSETUP_SETUP_AppId "Stimfit")
  set(CPACK_INNOSETUP_SETUP_PrivilegesRequiredOverridesAllowed "commandline")
  set(CPACK_PACKAGE_EXECUTABLES "stimfit;Stimfit")
  set(CPACK_COMPONENTS_ALL ${STF_COMPONENT_CORE})
  if(STF_ENABLE_PYTHON)
    list(APPEND CPACK_COMPONENTS_ALL ${STF_COMPONENT_PYTHON})
  endif()
  if(STF_BUILD_TESTS)
    list(APPEND CPACK_COMPONENTS_ALL ${STF_COMPONENT_TESTS})
  endif()

  set(CPACK_COMPONENT_CORE_DISPLAY_NAME "Stimfit Application")
  set(CPACK_COMPONENT_CORE_DESCRIPTION "Stimfit executable and required runtime dependencies")
  set(CPACK_COMPONENT_CORE_REQUIRED ON)
  set(CPACK_COMPONENT_PYTHON_DISPLAY_NAME "Embedded Python Runtime")
  set(CPACK_COMPONENT_PYTHON_DESCRIPTION "Bundled Python runtime, stdlib, DLLs, and selected site-packages")
  set(CPACK_COMPONENT_PYTHON_REQUIRED ON)
  set(CPACK_COMPONENT_TESTS_DISPLAY_NAME "Stimfit Tests")
  set(CPACK_COMPONENT_TESTS_DESCRIPTION "Stimfit test executable")
  set(CPACK_COMPONENT_PYTHON_DEPENDS ${STF_COMPONENT_CORE})
  set(CPACK_COMPONENT_TESTS_DEPENDS ${STF_COMPONENT_CORE})
else()
  set(CPACK_GENERATOR "TGZ")
endif()

include(CPack)
