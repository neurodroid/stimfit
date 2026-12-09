#!/bin/bash
set -euo pipefail

# Configure, build, and install Stimfit on macOS using CMake,
# including production of a macOS .app bundle.
#
# Usage:
#   ./build_macos_cmake.sh
#   ./build_macos_cmake.sh --with-python
#   ./build_macos_cmake.sh --without-python
#   ./build_macos_cmake.sh --test
#   ./build_macos_cmake.sh --with-python --install-prefix build/macos-app-py/install
#   ./build_macos_cmake.sh --generator "Unix Makefiles"
#
# Prefer Ninja when available; otherwise use Unix Makefiles in a separate
# build directory with a -makefiles suffix.
#
# Optional environment overrides:
#   PYTHON_EXECUTABLE=/opt/local/bin/python3.14

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=cmake/StimfitPresetHelpers.sh
source "${SCRIPT_DIR}/cmake/StimfitPresetHelpers.sh"

BUILD_DIR="build/macos-app"
INSTALL_PREFIX="build/macos-app/install"
GENERATOR="Ninja"
GENERATOR_EXPLICIT=0
BUILD_DIR_EXPLICIT=0
INSTALL_PREFIX_EXPLICIT=0
WITH_PYTHON=1
RUN_TESTS=OFF
DEFAULT_MACPORTS_PYTHON="/opt/local/bin/python3.14"

pick_python_for_cmake() {
  local requested="$1"
  local candidates=(
    "$requested"
    /opt/local/bin/python3.13
    /opt/local/bin/python3.12
    /opt/local/bin/python3.11
    /opt/local/bin/python3.10
  )

  for py in "${candidates[@]}"; do
    [[ -x "$py" ]] || continue
    if "$py" - <<'PY' >/dev/null 2>&1
import sys
import sysconfig
ok = sys.version_info[0] >= 3 and bool(sysconfig.get_config_var('INCLUDEPY')) and bool(sysconfig.get_config_var('LIBDIR'))
raise SystemExit(0 if ok else 1)
PY
    then
      echo "$py"
      return 0
    fi
  done

  return 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-python)
      WITH_PYTHON=1
      BUILD_DIR="build/macos-app-py"
      INSTALL_PREFIX="build/macos-app-py/install"
      shift
      ;;
    --without-python)
      WITH_PYTHON=0
      BUILD_DIR="build/macos-app-nopython"
      INSTALL_PREFIX="build/macos-app-nopython/install"
      shift
      ;;
    --build-dir)
      BUILD_DIR="$2"
      BUILD_DIR_EXPLICIT=1
      shift 2
      ;;
    --install-prefix)
      INSTALL_PREFIX="$2"
      INSTALL_PREFIX_EXPLICIT=1
      shift 2
      ;;
    --generator)
      GENERATOR="$2"
      GENERATOR_EXPLICIT=1
      shift 2
      ;;
    --test)
      RUN_TESTS=ON
      shift
      ;;
    -h|--help)
      sed -n '1,35p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ "$GENERATOR" == "Ninja" ]] && ! command -v ninja >/dev/null 2>&1; then
  if [[ "$GENERATOR_EXPLICIT" -eq 1 ]]; then
    echo 'ERROR: Ninja is not available on PATH. Install Ninja or use --generator "Unix Makefiles".' >&2
    exit 1
  fi
  echo "==> Ninja is not available; using Unix Makefiles"
  GENERATOR="Unix Makefiles"
fi

# CMake cannot change generators in an existing build tree. Keep the default
# Makefiles tree separate from the Ninja presets, preserving previous builds.
if [[ "$GENERATOR" == "Unix Makefiles" && "$BUILD_DIR_EXPLICIT" -eq 0 ]]; then
  BUILD_DIR="${BUILD_DIR}-makefiles"
  if [[ "$INSTALL_PREFIX_EXPLICIT" -eq 0 ]]; then
    INSTALL_PREFIX="${BUILD_DIR}/install"
  fi
fi

# An Xcode update can remove the SDK recorded by an earlier configure. Check
# before CMake clears the stale sysroot and reports a misleading compiler error.
if [[ -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
  CACHED_MACOS_SDK="$(sed -n 's/^CMAKE_OSX_SYSROOT:[^=]*=//p' "${BUILD_DIR}/CMakeCache.txt")"
  # Empty values and SDK names such as "macosx" are resolved by CMake.
  if [[ "$CACHED_MACOS_SDK" == /* && ! -d "$CACHED_MACOS_SDK" ]]; then
    {
      printf 'ERROR: The CMake cache in %s refers to a macOS SDK that no longer exists:\n  %s\n' \
        "${BUILD_DIR}/CMakeCache.txt" "$CACHED_MACOS_SDK"
      echo "This usually happens after an Xcode update and can cause the compiler check"
      echo "to fail with: ld: library 'System' not found"
      echo "Move the existing build directory aside and rerun this script, or select"
      echo "a fresh build and install directory with:"
      printf '  --build-dir %q --install-prefix %q\n' \
        "${BUILD_DIR}-fresh" "${BUILD_DIR}-fresh/install"
    } >&2
    exit 1
  fi
fi

stf_select_presets \
  "$WITH_PYTHON" \
  "macos-ninja-app-python" \
  "macos-ninja-app" \
  "macos-ninja-app-python-stimfit" \
  "macos-ninja-app-stimfit"

CONFIGURE_PRESET="$STF_CONFIGURE_PRESET"
BUILD_PRESET="$STF_BUILD_PRESET"

if [[ "$WITH_PYTHON" -eq 1 ]]; then
  PRESET_BUILD_DIR="build/macos-app"
else
  PRESET_BUILD_DIR="build/macos-app-nopython"
fi

cmake_configure_args=(
  --preset "$CONFIGURE_PRESET"
  -B "$BUILD_DIR"
  -G "$GENERATOR"
  -UCMAKE_MAKE_PROGRAM
  -USTF_USE_BIOSIG_SUBMODULE
  "-DCMAKE_INSTALL_PREFIX=${INSTALL_PREFIX}"
  "-DSTF_BUILD_TESTS=${RUN_TESTS}"
)

if [[ "$RUN_TESTS" == "ON" ]]; then
  cmake_configure_args+=( -DBUILD_TESTING=ON )
  # Build all targets, including the test executables needed for installation.
  BUILD_PRESET=""
fi

if [[ "$WITH_PYTHON" -eq 1 ]]; then
  PYTHON_EXECUTABLE_GUESS="${PYTHON_EXECUTABLE:-$DEFAULT_MACPORTS_PYTHON}"
  PYTHON_EXECUTABLE_GUESS="$(pick_python_for_cmake "$PYTHON_EXECUTABLE_GUESS")" || {
    echo "ERROR: Could not find a usable MacPorts Python 3 with development files (tried 3.14..3.10)." >&2
    exit 1
  }

  if [[ ! -x "${PYTHON_EXECUTABLE_GUESS}" ]]; then
    echo "ERROR: Python executable not found or not executable: ${PYTHON_EXECUTABLE_GUESS}" >&2
    exit 1
  fi

  PYTHON_BIN_DIR="$(dirname "${PYTHON_EXECUTABLE_GUESS}")"
  WX_CONFIG_CANDIDATE="${PYTHON_BIN_DIR}/wx-config"
  if [[ ! -x "${WX_CONFIG_CANDIDATE}" ]]; then
    PYTHON_FRAMEWORK_WX_CONFIG="$(${PYTHON_EXECUTABLE_GUESS} -c 'import pathlib, sys; print((pathlib.Path(sys.base_prefix) / "bin" / "wx-config").as_posix())')"
    if [[ -x "${PYTHON_FRAMEWORK_WX_CONFIG}" ]]; then
      WX_CONFIG_CANDIDATE="${PYTHON_FRAMEWORK_WX_CONFIG}"
    fi
  fi
  if [[ -x "${WX_CONFIG_CANDIDATE}" ]]; then
    cmake_configure_args+=( "-DwxWidgets_CONFIG_EXECUTABLE=${WX_CONFIG_CANDIDATE}" )
  fi

  cmake_configure_args+=( "-DPython3_EXECUTABLE=${PYTHON_EXECUTABLE_GUESS}" )

  echo "==> Python executable: ${PYTHON_EXECUTABLE_GUESS}"
fi

stf_print_preset_selection "$BUILD_DIR"
echo "==> Generator: ${GENERATOR}"

echo "==> Configuring"
cmake "${cmake_configure_args[@]}"

echo "==> Building"
stf_build_with_optional_preset "$BUILD_DIR" "$PRESET_BUILD_DIR" "$BUILD_PRESET"

if [[ "$RUN_TESTS" == "ON" ]]; then
  echo "==> Running tests"
  TEST_TARGET="test"
  if [[ "$GENERATOR" == "Xcode" ]]; then
    TEST_TARGET="RUN_TESTS"
  fi
  CTEST_OUTPUT_ON_FAILURE=1 CTEST_NO_TESTS_ACTION=error \
    cmake --build "$BUILD_DIR" --target "$TEST_TARGET"
fi

if [[ -e "$INSTALL_PREFIX" ]]; then
  echo "==> Removing existing install prefix: $INSTALL_PREFIX"
  rm -rf "$INSTALL_PREFIX"
fi

echo "==> Installing"
cmake --install "$BUILD_DIR" --prefix "$INSTALL_PREFIX"

APP_BUNDLE="${INSTALL_PREFIX}/stimfit.app"

if [[ -d "$APP_BUNDLE" ]]; then
  echo "==> App bundle created: $APP_BUNDLE"
  echo "==> Binary: ${APP_BUNDLE}/Contents/MacOS/stimfit"
else
  echo "ERROR: Expected app bundle not found at $APP_BUNDLE" >&2
  exit 1
fi
