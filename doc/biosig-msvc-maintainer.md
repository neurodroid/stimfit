# Maintaining MSVC biosig patches downstream

This repository keeps MSVC compatibility for biosig as a downstream patch queue.
Upstream biosig does not accept MSVC support, so patches are applied only to a
throwaway working copy outside the submodule tree.

Submodule builds are pinned to tested upstream master revision **939cb82d**
(`939cb82d0ba041d79388d15f97c9d7da3018bbf4`, BioSig 4.0.3),
through `cmake/StimfitBiosigVersion.cmake` and the recorded `src/biosig` commit.
The expected release metadata is 4.0.3 and is independent of the library
API/ABI version. Validation requires the exact Git commit and supersedes obsolete
revision/tag cache entries automatically. The Windows vcpkg manifest includes
libiconv for channel-label decoding.

The MSVC build requires **Visual Studio 2022 17.9 or newer** (`cl.exe`
19.39.33428 or newer). The patch enables `/std:clatest` for C sources so that
upstream `typeof` declarations and allocation casts can remain unchanged.
These options are set per source because the Visual Studio generator cannot
represent separate target-wide flags for mixed C/C++ targets.

Use the top-level `build_windows_msvc.ps1` for the standard Windows build;
it includes the embedded Python shell by default. The lower-level helper below
is intended for maintaining the patch queue. GNU awk (`gawk`) is required for
BioSig code generation on every platform; on macOS install it through MacPorts.

## Files involved

- Patch queue: `cmake/patches/biosig-msvc/*.patch`
- MSVC support files: `cmake/biosig-msvc/`
- Helper script: `cmake/PrepareBiosigMSVC.cmake`
- Stimfit preset using patched biosig:
  - Configure preset: `vs2022-vcpkg-wx-hdf5-biosig-patched`
  - Build preset: `vs2022-release-stimfit-biosig-patched`

The MSVC build copies the compatibility header into the staged BioSig tree
for use by BioSig's public headers and force-includes it while compiling the
library. Compiler workarounds use the C/C++ guard `_MSC_VER` and the CMake guard
`MSVC`. MXE uses GCC and the upstream BioSig build.

## One-time build flow on Windows

Quick wrapper (runs prepare + configure + build):

```powershell
./cmake/build-stimfit-with-patched-biosig.ps1
```

To skip patch preparation and reuse existing prepared biosig artifacts:

```powershell
./cmake/build-stimfit-with-patched-biosig.ps1 -SkipPrepare
```

1. Prepare patched biosig and build `biosig2shared`:

```powershell
cmake "-DCMAKE_PREFIX_PATH=$env:VCPKG_INSTALLED_DIR/x64-windows-ci-release" -P cmake/PrepareBiosigMSVC.cmake
```

2. Build Stimfit against the external patched biosig artifacts:

```powershell
cmake --preset vs2022-vcpkg-wx-hdf5-biosig-patched
cmake --build --preset vs2022-release-stimfit-biosig-patched
```

The helper script prints and writes the resolved paths to:

- `build/biosig-msvc-build/biosig-msvc-paths.cmake`

## Refreshing the patch queue

When updating the pinned biosig version, refresh patches from your local biosig
branch that contains MSVC fixes.

1. Checkout/update `src/biosig` to the pinned revision (currently `939cb82d0ba041d79388d15f97c9d7da3018bbf4`).
2. Rebase/update your biosig patch branch against that commit.
3. Export patch queue into this repository:

```powershell
git -C src/biosig format-patch --no-signature --base=939cb82d0ba041d79388d15f97c9d7da3018bbf4 939cb82d0ba041d79388d15f97c9d7da3018bbf4..feature/msvc2022-libbiosig -o ../../cmake/patches/biosig-msvc
```

4. Re-run helper script to verify patches still apply and build:

```powershell
cmake "-DCMAKE_PREFIX_PATH=$env:VCPKG_INSTALLED_DIR/x64-windows-ci-release" -P cmake/PrepareBiosigMSVC.cmake
```

If patch apply fails, resolve in the biosig patch branch, regenerate patch files,
and retry.

## Script options

The helper script accepts cache variables when invoked with `-D`:

- `STF_BIOSIG_SOURCE_DIR`: source repo (default `src/biosig`)
- `STF_BIOSIG_WORK_DIR`: patched working copy path
- `STF_BIOSIG_BUILD_DIR`: out-of-tree build path
- `STF_BIOSIG_PATCH_DIR`: patch queue directory
- `CMAKE_PREFIX_PATH`: dependency prefix containing libiconv
- `STF_BIOSIG_GENERATOR`: CMake generator (default VS 2022)
- `STF_BIOSIG_ARCH`: architecture (default `x64`)
- `STF_BIOSIG_CONFIG`: build config (default `Release`)
- `STF_BIOSIG_TARGETS`: targets to build (default `biosig2shared`)
- `STF_BIOSIG_CLEAN`: clean work/build dirs before prepare (default `ON`)
