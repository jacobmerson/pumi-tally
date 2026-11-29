# Get, build, and test the complete checkpoint

The two forks use the same branch: `backup/entity-walk-tally-2026-11-29`.

1. Clone that branch from both `jacobmerson` forks; initialize PumiPIC's data submodule.
2. Enter the existing CUDA dependency environment (or a separate OpenMP environment).
3. Build/install PumiPIC in Release with Cabana and the entity-native checks enabled.
4. Build PumiTally against that installation with `PUMITALLY_NATIVE_ENTITY_WALK=ON`.
5. Build the replay tests; run them with `PUMITALLY_FUSED_MAPPED=1 PUMITALLY_REPLAY_CHECK=1`.
6. Generate/replay the Wistell corpus and check its score; use reusable pinned buffers to reproduce the fastest GPU mode.

## Commands
These commands assume an existing **matching CUDA dependency environment** containing MPI,
Omega_h, Kokkos, Cabana, and EnGPar, with the CUDA compiler wrapper configured.
On the original workstation, enter it with
`spack -e /users/mersoj2/code/pumi-pic/spack/cuda build-env pumi-pic -- bash`.
Use a separate OpenMP dependency environment and separate build/install directories for CPU.

```bash
git clone --branch backup/entity-walk-tally-2026-11-29 --recurse-submodules \
  git@github.com:jacobmerson/pumi-pic.git
git clone --branch backup/entity-walk-tally-2026-11-29 \
  git@github.com:jacobmerson/pumi-tally.git
export PIC="$PWD/pumi-pic" TALLY="$PWD/pumi-tally"
export PIC_INSTALL="$PIC/build/review-install-cuda"

cmake -S "$PIC" -B "$PIC/build/review-cuda" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
  -DCMAKE_INSTALL_PREFIX="$PIC_INSTALL" -DENABLE_CABANA=ON \
  -DIS_TESTING=ON -DPS_IS_TESTING=ON -DBUILD_TESTING=ON \
  -DTEST_DATA_DIR="$PIC/pumipic-data" \
  -DPUMIPIC_BUILD_ENTITY_NATIVE_EXPERIMENT=ON
cmake --build "$PIC/build/review-cuda" --parallel 1
cmake --install "$PIC/build/review-cuda"
OMP_NUM_THREADS=2 OMP_PROC_BIND=false ctest --test-dir "$PIC/build/review-cuda" \
  -R '^entity_native_(bounds|precomputed_bounds|precomputed_particles)$' --output-on-failure

cmake -S "$TALLY" -B "$TALLY/build/review-cuda" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -Dpumipic_DIR="$PIC_INSTALL/lib/cmake/pumipic" \
  -DPUMITALLY_NATIVE_ENTITY_WALK=ON -DPUMITALLY_USE_KOKKOS_CUDA=ON
cmake --build "$TALLY/build/review-cuda" --parallel 1

cmake -S "$TALLY/test/replay" -B "$TALLY/build/review-replay-cuda" \
  -DCMAKE_BUILD_TYPE=Release \
  -Dpumipic_DIR="$PIC_INSTALL/lib/cmake/pumipic" \
  -DPUMITALLY_LIBRARY="$TALLY/build/review-cuda/libpumitally.a" \
  -DPUMIPIC_WALK_CORPUS_DIR="$PIC/test/benchmarks" \
  -DPUMITALLY_PROFILE_ONE_CALL=ON \
  -DPUMITALLY_COMPUTE_SANITIZER="$(command -v compute-sanitizer)"
cmake --build "$TALLY/build/review-replay-cuda" --parallel 1
PUMITALLY_FUSED_MAPPED=1 PUMITALLY_REPLAY_CHECK=1 \
  ctest --test-dir "$TALLY/build/review-replay-cuda" --output-on-failure
```

`PUMITALLY_NATIVE_ENTITY_WALK=ON` selects the private native entity adapter;
**`PUMITALLY_FUSED_MAPPED=1` selects the final measured input-fused path**.
Check for `MAPPED_FUSED used=1` and `state=0` in replay logs. A mapping fallback
is not a measurement of that path. Compute Sanitizer adds the sixth API test;
without it, five tests are registered. Build CUDA targets serially to avoid competing NVCC jobs.
Installation layouts using `lib64` need the corresponding `pumipic_DIR`.

For CPU, enter the existing OpenMP dependency environment, repeat with distinct
`review-cpu`/`review-install-cpu` directories, and set `PUMITALLY_USE_KOKKOS_CUDA=OFF`.
Omit `PUMITALLY_PROFILE_ONE_CALL` and `PUMITALLY_COMPUTE_SANITIZER` from the CPU
replay configuration. Use `OMP_NUM_THREADS=2 OMP_PROC_BIND=false` to reproduce the
reported CPU thread count. The same fused entry point uses ordinary host pointers on CPU.

The broader regression suite is `ctest --test-dir "$PIC/build/review-cuda" -L search
--output-on-failure`. It includes strict geometric cases exposing existing failures;
the checkpoint does not promise every legacy test passes. The targeted commands above
exercise the new bounds, storage, and public tally contracts. CPU additionally has
`entity_native_precomputed_geometry`, which is not built by the CUDA configuration.

## Replay a real mesh and check the score

The supplied Wistell mesh is external to Git. The validated oriented-box oracle is
`experiments/entity_walk/wistell-oracle.txt`. Do not use that oracle with a different mesh.

```bash
export MESH='/users/mersoj2/code/Pumi-Tally Example Case/wistell-D-bb-finemesh.osh'
export REPLAY="$TALLY/build/review-replay-cuda/replay_transport"
PUMIPIC_WALK_START=uniform "$REPLAY" generate "$MESH" \
  "$TALLY/experiments/entity_walk/wistell-oracle.txt" 1000000 0.83 \
  "$TALLY/build/wistell-1m-083.bin" input
PUMITALLY_FUSED_MAPPED=1 PUMITALLY_REPLAY_CHECK=1 PUMITALLY_PIN_REPLAY_INPUT=1 \
  "$REPLAY" bench "$MESH" "$TALLY/build/wistell-1m-083.bin" 3 resident \
  > "$TALLY/build/wistell-1m-083.log" 2>&1
python3 "$TALLY/test/replay/check_replay.py" "$TALLY/build/wistell-1m-083.log"
```

The pinned-input mode registers caller buffers once, outside the API timer.
Production callers must own and retain those registrations throughout the blocking call.
Omitting `PUMITALLY_PIN_REPLAY_INPUT` measures registration/unregistration each call.
Neither mode eliminates PCIe traffic: GPU threads read the mapped host inputs.
For the MFP/diameter=100 corpus, use the same geometry envelope as the sweep:
`PUMITALLY_COORDINATE_LIMIT=92932.1136149001`.

For a before/after executable, build a second PumiTally library with
`PUMITALLY_NATIVE_ENTITY_WALK=OFF` and
`PUMITALLY_SEARCH_INCLUDE_DIR="$TALLY/experiments/entity_walk/element_control"`,
then configure another replay build against that library. The public runner
`test/replay/run_replays.py --help` accepts both executables and input paths.
The captured sweep scripts under `experiments/entity_walk/captured_scripts` retain
original machine paths; they are archival records, not turnkey portable commands.

## Major changes and decisions

1. **Search integration and tests (PumiPIC).** The branch contains Fuad-derived search
   integration, consolidation, primitive cases, strict geometry regressions, and a
   fuzzing corpus with independent geometric oracles. Failing cases remain visible.
2. **Particle-owned persistent fields (PumiPIC).** State needed across rebuild/migration
   resides in particle members and is accessed through canonical native segments.
   Entity ID/dimension migrate; temporary status/parameter workspace stays outside the
   particle structure. A handoff must commit/rebase current position before migrating.
3. **Adjacency-driven entity walk (PumiPIC).** A region is a temporary carrier for
   scoring, not a second persistent particle location. Omega_h incidence and orientation
   codes select adjacent cells. A facet crossing normally takes its other cell directly;
   edge/vertex events enumerate their incident stars. Physical positions remain on the
   original segment and lengths use parameter differences.
4. **Shape-aware mesh preprocessing (PumiPIC).** Shared physical tolerances cover face/edge
   overlaps and include numerical error budgets. The retained FP64 precomputed path
   uses fixed scalar arithmetic during walking, with interval arithmetic at setup.
   It has no exact-predicate fallback in this path; generic geometry classes still
   contain other predicate implementations. Mesh/envelope rejection is explicit.
5. **Geometry-cache layout (PumiPIC).** Face data uses an eight-double hot plane record
   and nine-double projection record, retaining seventeen doubles per face. Cached face
   anchors avoid topology/coordinate gathers. An unused DPS element-degree allocation
   was removed. Sorting and four-lane cooperative tracing were not selected.
6. **Fused PumiTally execution.** Source checking, input consumption, the walk, and
   track-length scoring run within a fused backend loop. Each ray caches its fixed
   input weight. The public PumiTally facade is unchanged. Legacy staging buffers and
   paths remain available; the fused method bypasses their per-call staging work.
7. **Correctness checks.** A preexisting padded-slot host-weight read was fixed.
   Tests include analytic per-cell scores, inactive/padded particles, and pause/reactivation.
   Every accepted timing batch checks weighted total path length. A total-score check
   alone is not proof of correct per-cell attribution for arbitrary production geometry.
8. **Scope.** The measured PumiTally adapter is 3D, FP64, single MPI rank, DPS, with
   vacuum termination. Other particle backends have walker correctness checks, but
   the application speedups were not measured across those backends. Distributed
   entity-ID exchange, arbitrary exterior entry, nonconvex re-entry, and neutrals physics
   are not implemented by this adapter.

## Results and proof status

Accepted timings, raw logs, input hashes, and caveats are in
`experiments/entity_walk/final-sweep-results/`. The final source checkpoint reproduced
21.16 ms at one million particles and MFP/mean diameter 0.83, versus about 320 ms for
the original GPU API. This is a whole-driver gain, combining traversal, fusion, storage,
and input handling. CPU measurements use two OpenMP threads. Setup and source placement
are excluded. Benchmark-only seeded source preparation is preserved as a separate patch
and opt-in fixture, outside production code.

The updated mathematical report is in the PumiPIC branch at
`reports/entity-adjacency-hierarchy-bounds.tex` (and its PDF). It proves the geometric
cover/admission statements with explicit shape and floating-point assumptions and
states the additional conditions required by the current fast walk. Passing
`precomputed::prepare` is not, by itself, a proof of unconditional traversal completion.
The historical reference resolver theorem must not be attributed to unimplemented code.

The proof audit reproduced two current noncompletion cases: a translated regular-cube
boundary tangency with an insufficient inner numerical floor, and a short interior-face
flight where tolerance-valid star selection conflicts with the main loop's roundoff-only
outside/slope guards. The latter occurs even with the floor satisfied. Both return
`unresolved`; neither is an observed silent particle deletion. No production tracing
code was changed during this documentation/proof audit.

With a CPU PumiPIC installation, the report's standalone reproductions can be built as:

```bash
cmake -S "$PIC/reports/examples" -B "$PIC/build/proof-audit" \
  -DCMAKE_BUILD_TYPE=Release -Dpumipic_DIR="$PIC/build/review-install-cpu/lib/cmake/pumipic"
cmake --build "$PIC/build/proof-audit" --parallel 1
OMP_NUM_THREADS=2 "$PIC/build/proof-audit/tangency_audit"
OMP_NUM_THREADS=2 "$PIC/build/proof-audit/nearface_audit"
python3 "$PIC/reports/examples/verify_nearface.py"
```

The programs are diagnostics, not registered passing CTests. Add
`--require-completion` to make them strict regressions: they currently return failure
because they expose the documented gaps. The rational arithmetic is an **offline oracle**;
it is not used by the particle walk. The report separates proved local classification,
a sufficient shape/sizing/numerical-floor window, a restricted fast-traversal theorem,
and the unimplemented historical general resolver.
