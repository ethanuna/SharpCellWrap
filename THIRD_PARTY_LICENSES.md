# Third-Party Licenses (`SharpCellWrap`)

`SharpCellWrap` itself is licensed under the **MIT License** (`LICENSE`).
All core in-process C++ and Python dependencies are strictly permissive or file-isolated MPL-2.0, with **zero GPL, AGPL, LGPL, or Non-Commercial contamination** in the core library, CLI binary, or Python extension.

## Core In-Process Dependencies (Enforced by `tools/check_repo_rules.py`)

| Component | License | Role & Compliance Notes |
| :--- | :--- | :--- |
| **Geogram** (`BrunoLevy/geogram`) | BSD-3-Clause | Exact co-refinement (`GEO::mesh_intersect_surface`), AABB, exact triangle predicates, 3D Delaunay (`PDEL` / `BDEL`). Built with `GEOGRAM_WITH_TETGEN=OFF`, `GEOGRAM_WITH_TRIANGLE=OFF`, `GEOGRAM_WITH_VORPALINE=OFF`, `GEOGRAM_WITH_GRAPHICS=OFF`, `GEOGRAM_WITH_LUA=OFF`, `GEOGRAM_WITH_HLBFGS=OFF`, `GEOGRAM_WITH_LEGACY_NUMERICS=OFF` (hard-asserted in `CMakeLists.txt`). |
| **Sandia Verdict** (`sandialabs/verdict`) | BSD-3-Clause | Triangle quality metrics (`tri_minimum_angle`, `tri_scaled_jacobian`). |
| **Intel Embree 4** (`RenderKit/embree`) | Apache-2.0 | High-performance ray-tracing acceleration for outward visibility and tet-face intersection weighting. |
| **Intel oneTBB** (transitive via Embree) | Apache-2.0 | Parallel task runtime. |
| **Eigen3** | MPL-2.0 | Dense linear algebra, built with `-DEIGEN_MPL2_ONLY`. |
| **libigl** (header subset only) | MPL-2.0 (file-isolated) + MIT (`FastWindingNumberForSoups.h`, Side Effects Software Inc.) | Uses ONLY `igl/winding_number_antipodal.h`, `igl/fast_winding_number.h` (`FastWindingNumberForSoups.h`, MIT), and `igl/embree/EmbreeIntersector.h`. Zero `#include` from `igl/copyleft/` or `triangle/`. |
| **nanobind** (`wjakob/nanobind`) | BSD-3-Clause | Optional zero-copy C++17 / NumPy Python bindings (`SCW_BUILD_PYTHON=ON`). |
| **Catch2** (test-only) | BSL-1.0 | C++ unit & integration test framework (`SCW_BUILD_TESTS=ON`), never linked into production libraries. |

## Optional Out-of-Process Dynamically-Linked Tools

| Component | License | Isolation Guarantee |
| :--- | :--- | :--- |
| **OpenCASCADE Technology (OCCT)** | LGPL-2.1-only with `OCCT_LGPL_EXCEPTION.txt` | Built ONLY when `SCW_BUILD_STEP_TOOL=ON` as a standalone dynamically-linked CLI (`tools/step_tess/scw_step_tess`). Never statically linked into `scw_core`, `sharpcellwrap`, or `sharpcellwrap._core`. |

## External Evaluation / Benchmark Datasets (Not Bundled in Repository)

| Dataset | License | Usage Boundary |
| :--- | :--- | :--- |
| `nvidia/AeroZoo` (v1.3) | CC BY 4.0 | External public aerodynamic benchmark via `$AEROZOO_DIR`. |
| `nvidia/HiLiftAeroML` | CC BY 4.0 | External public high-lift aerospace benchmark via `$HILIFT_DIR`. |
| `MAMBO` | CC BY 4.0 / Apache-2.0 | External public CAD sharp-feature benchmark via `$MAMBO_DIR`. |
| `Thingi10K` (metadata-cleared subset) | CC0 / Public Domain / CC-BY / BSD only | External public watertight stress benchmark via `$THINGI10K_RAW_DIR` (strictly excluding NC / SA / GPL entries). |
| `DrivAerML` (`neashton/drivaerml`) | CC BY-SA 4.0 | Strictly external evaluation input via `$DRIVAERML_DIR`; never redistributed or relicensed. |
