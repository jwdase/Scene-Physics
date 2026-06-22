# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Scene-Physics investigates whether probabilistic models can reconstruct 3D scene structure while incorporating physical properties. The core idea: use GPU-parallel physics simulation to evaluate many placement proposals simultaneously, then pick the best via importance sampling.

## Running Scripts

The active workflow is driven by `simulation/sim_sampling.py`. Run from `src/scene_physics/` using `uv run`, passing an optional scene name (defaults to `scene002`):

```bash
cd src/scene_physics
uv run simulation/sim_sampling.py [scene_name]      # e.g. scene005
```

The `__main__` block resolves everything from a single `scene_name` under `<repo>/resources/generated_scenes/<scene_name>/`. The path is anchored to the script (`Path(__file__).resolve().parents[3]`), so it is cwd-independent:

| Input | Path (relative to the scene dir) |
|-------|----------------------------------|
| Scene USD  | `data/<scene>_physics.usdc` |
| Priors     | `data/<scene>_modified_priors.json` |
| Truth      | `data/<scene>_truth.json` |
| Makeup     | `data/<scene>_makeup.json` |
| Output dir | `results/` (pre-created by the generator) |

`NUM_WORLDS` (default 15) and `NUM_EPOCHS` (default 50) are read from the environment. Outputs (point cloud, target/likelihood plots, `sampling.txt`, `final_world.usdc`) land under `results/`. The generated dataset is **not** checked into git — generate it first (see *Scene Dataset Generation*) or copy a dataset into `resources/generated_scenes/`.

Dev tooling (run from project root):
```bash
uv run black .
uv run isort .
uv run pytest
```

To **generate a benchmark dataset of scenes** (a separate workflow that produces the USD + priors/truth that a sampling run consumes), see the **Scene Dataset Generation** section below:
```bash
cd src/scene_physics
uv run python -m scene_physics.data_gen.scene_gen
```

## Canonical Script Structure

`simulation/sim_sampling.py::run_importance_sampling(scene_usd, prior_json, truth_json, intrinsics, scene_makeup, save_dir, iterations=20)` is the canonical entry point. It runs eight phases:

**Step 0 — Plot the target scene**
```python
plot_target_scene(truth_json, save_dir)        # scatter of truth XY → target_scene.png
```

**Step 1 — Render the ground-truth point cloud**
```python
point_cloud = gen_save_point_cloud(scene_usd, intrinsics, f"{save_dir}/point_cloud.ply")
```
Loads the USD into a single-world `ModelBuilder` (+ ground plane), runs `SingleWorldCamera` once, saves the cloud as `.ply`.

**Step 2 — Build the parallel worlds**
```python
model, objects = build_worlds(scene_usd, scene_makeup)
```
Loads the USD into a "blueprint" `ModelBuilder`, then `replicate`s it `NUM_WORLDS` times into the real builder (shared ground plane, Z-up). Returns the finalized `model` and an `Object_Collection` whose `Body` entries track per-world body indices via `allocs`.

**Step 3 — Build the likelihood**
```python
multiCamera = MultiWorldCamera(intrinsics, model, num_worlds=NUM_WORLDS)
likelihoodf = ParallelPhysicsLikelihood(multiCamera, point_cloud, model)
```
The camera owns the `SensorTiledCamera`, ray buffer, and per-world `camera_transforms`. The likelihood owns the XPBD solver + reusable state buffers and a baseline score.

**Step 4 — Insert priors on the dynamic objects**
```python
objects.assign_priors(prior_json, ExpDecayProposal, iterations, base_rng)
```
Reads per-object priors from JSON and constructs a `Proposer` (here `ExpDecayProposal`) on each `Dynamic` body listed in the JSON. Statics and unlisted objects are skipped.

**Step 5 — Build the sampler and initialize**
```python
scene   = model.state()
sampler = ImportanceSampler(objects, likelihoodf, scene, save_dir)
sampler.initialize()                 # objects.initialize(scene): seed initial proposals
```
`initialize` only seeds the **Hidden** objects (places their `initial_proposal`); Observed objects keep their USD/ground-truth poses. `ImportanceSampler.__init__` opens `save_dir/sampling.txt` and writes a header.

**Step 6 — Run Gibbs importance sampling**
```python
sampler.gibb_sample(iterations=iterations)
```
Each iteration picks a random **Hidden** object (`objects.get_random()`), proposes a new pose for it (`obj.propose`), re-scores all worlds via `physics(scene, self.objects)`, and logs `iteration,object,max_likelihood`.

**Step 7 — Feed truth + generate plots**
```python
objects.assign_correct(truth_json)   # attaches Body.correct from truth
sampler.gen_plots(save_dir)          # max_likelihood.png, avg_likelihood.png
objects.gen_plots(save_dir)          # per-Hidden: XY scatter, std schedules, *_positions.npy, *_best.txt
```

**Step 8 — Build the final world and save**
```python
build_final_world(scene_usd, objects, save_dir)   # repose USD at each Hidden's best pose → final_world.usdc
```

Returns `(scene, model, likelihoodf)`.

## Active Sampling-Path File Map

What each file on the `sim_sampling` path is responsible for, and its key public surface:

| File | Responsibility | Key symbols |
|------|----------------|-------------|
| `simulation/sim_sampling.py` | Entry point + orchestration; `__main__` resolves a scene name → paths, builds `Scene_Makeup`, calls `run_importance_sampling`. | `run_importance_sampling(...)`, `build_worlds`, `NUM_WORLDS`, `NUM_EPOCHS` |
| `properties/structs.py` | Scene roster + role partition; dict-like body container. | `Scene_Makeup(static, observed, hidden)`, `Object_Collection`, `object_collection(model, makeup, num_worlds)` |
| `properties/shapes.py` | Per-body taxonomy + per-body state/IO (proposals, best score, plots). | `Body`, `Static`, `Dynamic`, `Observed`, `Hidden` |
| `sampling/proposals.py` | Prior parsing + proposal kernels + std schedules. | `Prior`, `Proposer`, `XYProposer`, `XYZQProposer`, `NoDecayProposal`, `ExpDecayProposal` |
| `sampling/importance.py` | The Gibbs importance-sampling loop + likelihood logging/plots. | `ImportanceSampler(objects, likelihood, state, save_dir)` |
| `likelihood/likelihoods.py` | Scoring: visual `still` + composite `physics` (forward-sim). | `ParallelPhysicsLikelihood`, `still`, `physics`, `run_simulation` |
| `likelihood/likelihoods_functions.py` | Point-cloud match kernels. | `compute_likelihood_score`, `compute_likelihood_score_batch` |
| `visualization/camera.py` | Depth / point-cloud rendering wrappers. | `Camera`, `SingleWorldCamera`, `MultiWorldCamera`, `look_at_transform` |
| `configs/camera.py` | Camera intrinsics + the shared viewpoint. | `CameraIntrinsics`, `default_camera` |
| `configs/likely.py` | Composite-likelihood weights. | `LAMBDA_POINT / PENETRATION / MOVEMENT / ROT` |
| `configs/solver.py` | Shared XPBD / contact defaults. | `GRAVITY`, `DENSITY`, `SOLVER_ITERS`, `SUBSTEPS`, `DT` |
| `utils/plots.py` | GT point cloud, target-scene plot, final-world export. | `gen_save_point_cloud`, `plot_target_scene`, `build_final_world` |

### Input data files (per scene)

The examples below all describe **one** illustrative scene — hidden target `square_wood_block`, occluder `jug04`, surrounders `vase_05` / `coffeemug` / `orange` / `b03_loafbread` (the last dropped onto the block as the resting-contact probe). Values are illustrative.

- **`<scene>_physics.usdc`** — settled layout USD (`add_usd`-readable). The table is a static collider, so only dynamics become bodies in `model.body_key`. On disk it is the binary USD-crate format; the USDA-equivalent structure is:
  ```usda
  #usda 1.0
  ( upAxis = "Z"  metersPerUnit = 1 )

  def Xform "World"
  {
      def Xform "dining_room_table" (prepend apiSchemas = ["PhysicsCollisionAPI"])
      {                                   # static: collider, no RigidBodyAPI → not a body
          def Mesh "mesh" { ... }
      }
      def Xform "square_wood_block" (
          prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "PhysicsCollisionAPI"]
      )
      {
          float3 xformOp:translate = (0.02, 0.05, 0.755)
          quatf  xformOp:orient    = (1, 0, 0, 0)     # USD authors (w, x, y, z)
          def Mesh "mesh" { ... }
      }
      # … one Xform per dynamic object (jug04, vase_05, coffeemug, orange, b03_loafbread)
  }
  ```
  The leaf prim name (`square_wood_block`) is the key used by the three JSON files. ⚠️ USD `orient` is stored **(w, x, y, z)**, whereas the JSON files below use **XYZW** — `add_usd` readback reconciles them.
- **`<scene>_makeup.json`** — role partition. `sim_sampling` reads only `static`/`observed`/`hidden` into `Scene_Makeup`; `occluder`/`target` are generator bookkeeping.
  ```json
  {
    "static":   ["dining_room_table"],
    "observed": ["jug04", "vase_05", "coffeemug", "orange", "b03_loafbread"],
    "hidden":   ["square_wood_block"],
    "occluder": "jug04",
    "target":   "square_wood_block"
  }
  ```
- **`<scene>_modified_priors.json`** — one entry per dynamic object, in the *Priors* schema. Observed objects' mean = their own truth; the hidden target's mean = the **occluder's** XY (here `jug04`'s) at table-top Z. A **hand-edited copy** of the generator's `<scene>_priors.json` (same schema); nothing generates the `_modified_` variant automatically.
  ```json
  {
    "square_wood_block": {
      "position": [0.03, -0.12, 0.74, 0.0, 0.0, 0.0, 1.0],
      "pos_std": 0.1, "rot_std": 0.1,
      "x_min": -0.45, "x_max": 0.45,
      "y_min": -0.30, "y_max": 0.30
    },
    "jug04": {
      "position": [0.03, -0.12, 0.84, 0.0, 0.0, 0.13, 0.991],
      "pos_std": 0.1, "rot_std": 0.1,
      "x_min": -0.45, "x_max": 0.45,
      "y_min": -0.30, "y_max": 0.30
    }
    // … one block per dynamic object
  }
  ```
- **`<scene>_truth.json`** — flat `{name: [x,y,z,qx,qy,qz,qw]}` settled poses for the table + every dynamic object; used for the target-scene plot and `assign_correct` (the red truth marker on the per-object XY plots). Note `b03_loafbread` shares the block's XY at a higher Z — it is resting on the target.
  ```json
  {
    "dining_room_table": [0.00,  0.00, 0.37,  0.0, 0.0, 0.00, 1.000],
    "square_wood_block": [0.02,  0.05, 0.755, 0.0, 0.0, 0.00, 1.000],
    "jug04":             [0.03, -0.12, 0.840, 0.0, 0.0, 0.13, 0.991],
    "vase_05":           [-0.21, 0.18, 0.810, 0.0, 0.0, 0.00, 1.000],
    "coffeemug":         [0.22,  0.11, 0.790, 0.0, 0.0, 0.40, 0.916],
    "orange":            [-0.15,-0.20, 0.780, 0.0, 0.0, 0.00, 1.000],
    "b03_loafbread":     [0.02,  0.05, 0.790, 0.0, 0.0, 0.05, 0.999]
  }
  ```

## Object Taxonomy (`properties/structs.py` + `properties/shapes.py`)

`Scene_Makeup` (in `properties/structs.py`) partitions named objects into three roles:

| Class | Role |
|-------|------|
| `Static`   | Kinematic; no proposer assigned |
| `Observed` | Dynamic; visible in the GT render, kept at its USD pose |
| `Hidden`   | Dynamic; not directly visible, sampled via importance sampling |

The body classes (`Body`, `Static`, `Dynamic`, `Observed`, `Hidden`) live in `properties/shapes.py`. Each `Body` carries `name`, `allocs` (numpy array of this object's body index in every replicated world), `num_worlds`, and `correct` (filled by `assign_correct`). `Dynamic` adds `prior`, `proposer`, a running `best = (likelihood, pose)`, and a `plots` history; its `initialize` / `propose` read `state.body_q`, overwrite this object's `allocs` rows with new proposals, and write the array back as a `wp.array`.

`Object_Collection` (in `properties/structs.py`) holds `objects: dict[name, Body]` and `dynamic: list` (populated at `initialize` with the **Hidden** objects only — those are what `get_random` samples). Key methods: `assign_priors(prior_json, proposer_cls, iterations, rng)`, `assign_correct(truth_json)`, `initialize(state)`, `get_random()`, `gen_plots(save_dir)`, `finalize(model)`.

`object_collection(model, scene_makeup, num_worlds)` walks `model.body_key`, takes `name = body_name.split('/')[-1]`, asserts the name is in `scene_makeup`, constructs the right subclass with `num_worlds`, appends each world's body index via `.add(i)`, then `finalize`s (turns each `allocs` list into a numpy array). **Caveat:** for generated scenes the table is a static collider (not a body) and the `add_ground_plane()` in `build_worlds` adds no named body, so only dynamics appear in `model.body_key` and every name is in the makeup — the assert won't trip. It *will* trip on any USD that contains a body absent from `Scene_Makeup`; add the offending name to a role or skip it.

## Priors (`<scene>/data/<scene>_modified_priors.json`)

`sim_sampling` loads `<scene>_modified_priors.json` — a hand-edited copy of the generator's `<scene>_priors.json` (identical schema; the `_modified_` file is where you tweak means / bounds / stds before a run). Each entry has the shape:

```json
{
  "f10_apple_iphone_4": {
    "position": [x, y, z, qx, qy, qz, qw],
    "pos_std":  0.1,
    "rot_std":  0.1,
    "x_max":  0.5, "x_min": -0.5,
    "y_max":  0.5, "y_min": -0.5
  }
}
```

`sampling/proposals.py::Prior.__init__` parses this dict. Only objects listed in the JSON receive a proposer; unlisted ones (e.g. statics) are skipped.

## Proposer (`sampling/proposals.py`)

`Prior(json_dict)` parses one prior entry (`position` 7-vec, `pos_std`/`rot_std`, `x/y_min/max`); `Prior.xform` returns the 7-vector mean transform.

`Proposer(rand_seed, num_worlds, prior, iterations)` — base class. Holds `self.rng`, `num_worlds`, `iterations`, `_cur_pos_std`/`_cur_rot_std` (seeded from the prior), and records the std schedule for plotting. Subclasses implement `initial_proposal()` / `propose()` and the schedule hooks `_update_pos_std` / `_update_rot_std` (run via `_update()` after each proposal). `_apply_bounds` clips the X and Y columns to `prior.x_min/max`, `prior.y_min/max` — the table-top plane (Z is height in Z-up).

Two proposal **geometries**:
- `XYProposer` — perturbs **only X/Y** (`_cur_rot_std` forced to 0; rotation untouched). `initial_proposal()` → `(num_worlds, 7)`: row 0 = prior mean, rows `[1:]` add Gaussian XY noise. `propose(positions, weights)` → keep argmax in row 0, resample rows `[1:]` from `positions` by `weights` (particle filter), add XY noise.
- `XYZQProposer` — full 6-DoF: perturbs XYZ plus an axis-angle rotation (`_gen_rotations`). Its `propose` builds rank-based weights internally (`argsort` ranks → normalized) before resampling.

Two **schedules** (both subclass `XYProposer`):
- `NoDecayProposal` — fixed std.
- `ExpDecayProposal` — multiplies the stds by `0.5 ** (NUM_HALVING / iterations)` each step (≈ `NUM_HALVING=2` halvings over the run). **This is the proposer `sim_sampling.py` uses.**

Note `initial_proposal()` now takes **no argument** (`num_worlds` is stored on the proposer); `propose(positions, weights)` takes the current per-world poses and a `(num_worlds,)` weight/likelihood vector.

## Likelihood (`likelihood/likelihoods.py`)

`ParallelPhysicsLikelihood(camera, target_point_cloud, model, ...)`:

- `still(scene)` — render `scene` once, return `(num_worlds,)` point-cloud scores − `baseline_score`. `baseline_score = compute_likelihood_score(target, target)` (self-comparison), so `still` scores are *deltas* from a perfect match.
- `run_simulation(scene)` — forward-sim `frames`×`substeps` XPBD steps (ping-pong states), return the settled state.
- `physics(scene, object_collection)` — the **composite rank likelihood**. It ranks worlds on four factors, normalizes each rank vector, and returns the weighted sum:
  - `sim` — `still` visual match (higher = better),
  - `pen` — initial interpenetration from `_get_penetration` (lower = better; **currently a stub returning zeros**, so this factor is uniform/inert),
  - `disp` — total L2 displacement of all `Dynamic` bodies across `run_simulation` (lower = more physically stable),
  - `rot` — total quaternion rotation of all `Dynamic` bodies across `run_simulation`.

  Combined as `LAMBDA_POINT·sim + LAMBDA_PENETRATION·pen + LAMBDA_MOVEMENT·disp + LAMBDA_ROT·rot`, with the `LAMBDA_*` weights from `configs/likely.py` (all `1` today). Intuition: a world that both looks right **and** barely moves/rotates when simulated forward is the most plausible reconstruction. Because the factors are combined by **rank** (not `exp(score)`), a smooth penalty only bites when it changes ordering — see the Design Note caveat.

## Camera (`visualization/camera.py`; intrinsics in `configs/camera.py`)

`Camera` is the base: it wraps a `SensorTiledCamera`, computes pinhole rays, and builds a `(1, num_worlds)` `camera_transforms` so every world shares the viewpoint. `SingleWorldCamera(intrinsics, model)` (num_worlds=1, the GT render) and `MultiWorldCamera(intrinsics, model, num_worlds)` (batched render) override `render`.

`CameraIntrinsics(width, height, fov_degree, max_depth=4.0, eye, target, up)` lives in `configs/camera.py`; `default_camera` is 640×480, fov 60°, Z-up with `eye=(0,-1.5,1.5)`, `target=(0,0,0)`, `up=(0,0,1)`. `configs/camera.py` is the **single source of truth** for the viewpoint, shared by the dataset generator's occlusion check and the sampling run (it also has `camera_to_dict` / `camera_from_dict` / `save_camera_config` / `load_camera_config` JSON helpers).

## Key Conventions

- **Up axis**: Z-up. `eye=(0, -1.5, 1.5)` looks from −Y at the origin. The table top is the XY plane; objects rest on it (height varies with the table AABB).
- **Quaternions**: XYZW ordering. `body_q` rows are `[x, y, z, qx, qy, qz, qw]`.
- **Static bodies**: dynamics settle with `density=DENSITY`; statics are colliders, not bodies (the table is added via `add_shape_box`/mesh, not as a dynamic body).
- **GPU transfers**: prefer `jnp.array(...)` / DLPack over round-tripping through `.numpy()`. The per-body proposal path does go through numpy (`Dynamic._warp_to_numpy`/`_numpy_to_warp`) because the proposers are numpy/scipy.
- **Working directory**: always run from `src/scene_physics/`. `sim_sampling.py::__main__` resolves scene paths from an **absolute** root anchored to the script (`Path(__file__).resolve().parents[3]`), so it no longer depends on cwd — but `data_gen` and the dev tooling still assume `src/scene_physics/`.

## Architecture Diagram

```
gen_save_point_cloud(scene_usd, intrinsics)        # single-world ground-truth render
    └── ModelBuilder + add_ground_plane + add_usd
    └── SingleWorldCamera.render → (H,W,3) point cloud → save .ply

build_worlds(scene_usd, scene_makeup)
    ├── blueprint = ModelBuilder().add_usd(...)
    └── builder.add_ground_plane(); builder.replicate(blueprint, NUM_WORLDS, spacing=0)
         └── model = builder.finalize()
         └── object_collection(model, scene_makeup, NUM_WORLDS)
              └── walks model.body_key → Static / Observed / Hidden

ParallelPhysicsLikelihood(MultiWorldCamera, target_pc, model)
    ├── SolverXPBD + ping-pong state buffers
    ├── still(scene)            → visual match
    └── physics(scene, objects) → rank-composite (visual + penetration + displacement + rotation)

Object_Collection.assign_priors(prior_json, ExpDecayProposal, iterations, rng)
    └── for each name in JSON:
         └── Dynamic.set_proposer(child_rng, prior_dict, ExpDecayProposal, iterations)
              ├── self.prior    = Prior(prior_dict)
              └── self.proposer = ExpDecayProposal(child_rng, num_worlds, prior, iterations)

ImportanceSampler(objects, likelihood, model.state(), save_dir)
    ├── initialize()              → seed Hidden objects' initial proposals
    └── gibb_sample(iterations)   → pick random Hidden, propose, re-score, log

build_final_world(scene_usd, objects, save_dir)    → repose USD at each Hidden's best → final_world.usdc
```

---

## Scene Dataset Generation (`data_gen/`)

Generates a benchmark dataset of `~N` scenes — each a self-contained copy of the `scene01/data/` layout — from the raw OBJ library in `resources/objects/objects/`. Every scene is a physically settled tabletop: a static table, one **hidden** occluded target (a flat-laid wood block), a generator-drawn **occluder** in front of it, and several **observed** surrounders — one of which is dropped to **rest on the hidden target** as a physics-interaction probe (a *visible* object whose settled pose couples, via physics, to the *hidden* block's). The output is drop-in for `sim_sampling.py`.

**Files**
- `data_gen/object_library.py` — load `.obj` → Z-up `newton.Mesh` (+ AABB / `center` / `height`), `lru_cache`d; `available_objects()`, `sample_objects(...)`.
- `data_gen/usd_export.py` — `write_layout_usd(...)` authors a `scene01`-style physics USD; `safe_usd_name(...)`.
- `data_gen/scene_gen.py` — the Drop-&-Settle generator: `SceneSpec`, `generate_scene`, `generate_dataset` (sequential), `generate_dataset_parallel` (batched single-GPU).
- `data_gen/__init__.py` — re-exports the public API.

**Run** (from `src/scene_physics/`): `uv run python -m scene_physics.data_gen.scene_gen` runs the `__main__` block, which calls **`generate_dataset_parallel`** (batched single-GPU generation, see below) and writes to `src/scene_physics/generated_scenes/` — that path is anchored to the script, so it no longer depends on the cwd. Edit `__main__` to configure, or call programmatically:
```python
from scene_physics.data_gen import (
    SceneSpec, generate_dataset, generate_dataset_parallel, available_objects,
)
spec = SceneSpec(
    target="square_wood_block",                  # flat-laid -> stable ~7.7x7.7 cm, 3 cm-tall platform
    pool={
        "mid_height": ["jug04", "bee", "glass1", "int_kitchen_accessories_le_creuset_bowl_30cm",
                       "b05_coffee_grinder", "b04_candle_holder_metal", "vase_05"],
        "small":      ["b03_loafbread", "bung", "orange", "pepper", "coffeemug", "coffeecup004_fix",
                       "shark", "heart", "banana_fix2", "star_wood_block",
                       "round_coaster_stone", "f10_apple_iphone_4", "b03_cocacola_can_cage"],
    },
    n_mid=2, n_small=3)                          # -> 6 placed objects/scene (target + 2 mid [1 occluder] + 3 small)
# Sequential oversample-and-filter (one world per attempt):
generate_dataset(spec, n_scenes=100, out_root="generated_scenes", seed=0)
# OR batched single-GPU: settle `num_worlds` candidate scenes at once, keep passers (one
# process, one GPU, no sharding). Size num_worlds to the card (~64 on an 80 GB H100):
generate_dataset_parallel(spec, n_scenes=100, out_root="generated_scenes", num_worlds=64, seed=0)
```
`SceneSpec(target, pool, n_mid=2, n_small=3, table="dining_room_table")`: you name the target; `pool` is a role-split dict (`{"mid_height": [...], "small": [...]}`). Each scene samples exactly `n_mid` mid-height objects and `n_small` small ones (each accepts an `int` or a `(lo, hi)` range). The **occluder is a height-weighted draw from the sampled `mid_height` objects and counts toward `n_mid`** (so `n_mid` must be ≥ 1); the remaining mid + all small objects are the surrounders. **Curate each list to tabletop scale**: `mid_height` are the occluder candidates (a tall occluder buries the object resting on the low block — see *Physics-interaction probe* below), `small` are the surrounders (several squat enough to be stacked on the block). `available_objects()` lists the ~193 names.

**Per-scene output** under `<out_root>/sceneNNN/`:
- `data/sceneNNN_physics.usdc` — layout USD, re-readable by `add_usd` (identical structure to `scene01_physics.usdc`).
- `data/sceneNNN_truth.json` — `{name: [x,y,z,qx,qy,qz,qw]}` for the table + every dynamic object (settled poses).
- `data/sceneNNN_priors.json` — per dynamic object, in the `scene01` prior schema.
- `data/sceneNNN_makeup.json` — `{static, observed, hidden, occluder, target}`, ready to build `Scene_Makeup`.
- `results/` — empty, pre-created (so the GT render won't `FileNotFoundError`).
- At the dataset root: `<out_root>/scene_stats.txt` — a tab-separated log written incrementally, one row per saved scene (`occluded_fraction`, `occluder`, `candidate`, `surrounders`), a header (`target`, `occlusion_thresh`, `seed`, and `num_worlds` for the batched path) and a final yield footer.

**Pipeline** (one candidate scene; both drivers below are *oversample-and-filter* — a rejected candidate is **discarded, never retried**):
1. `_sample_placements` — the **occluder is a height-weighted random draw** (`_draw_occluder`, `OCCLUDER_HEIGHT_BIAS` — not always the tallest, so a shorter occluder is sometimes chosen and the resting object can show above it) from the `mid_height` pool; surrounders are the remaining mid + all `small` picks. XY placed by **rejection sampling** so footprints don't overlap (the main cause of XPBD blow-ups); target near table center, laid flat via `TARGET_BASE_QUAT`; occluder just in front on the **−Y (camera) side**. With probability `P_STACK` one **small, squat** surrounder (`STACK_MAX_FOOT`/`STACK_MAX_HEIGHT`) is dropped onto the target's top to rest on it. Initial orientation = random yaw about Z, dropped `DROP_LIFT` above the table.
2. `_build_model` (single world) / `_add_table_and_dynamics` (shared helper) — Z-up `ModelBuilder`; table = static collider via **`add_shape_box`** spanning the table AABB (top face at `aabb_max[2]`); dynamics via `add_shape_convex_hull`. The box replaced an `add_shape_mesh` table collider: the table `.obj` is a thin shell that dropped objects tunnelled through under the stacking impact, so **settling uses a solid box** while rendering and the exported USD keep the full visual mesh.
3. `_settle` — XPBD (`SUBSTEPS`×`SOLVER_ITERS`) until `max|body_qd| < REST_THRESH` or `MAX_SETTLE_FRAMES`.
4. **Validate** — `at_rest`, `_on_table` (each object's world AABB-center over the table), and `_occluded_fraction(target) ≥ OCCLUSION_THRESH`. For a stack scene also: the stacked object is in **true contact** with the target (`_contact_pair_exists` after re-colliding at the tight `STACK_CONTACT_MARGIN`), is **resting on its top face** (`_rests_on_target`, within `STACK_REST_Z_TOL`), and stays **visible** (`_visible_fraction ≥ STACK_VISIBLE_THRESH`). Any failure → the candidate is discarded.
5. `_write_artifacts` — emit the four files + `results/`.

Heavy GPU objects are localized per candidate/batch and `gc.collect()`'d → steady-state memory (runs on an 8 GB GPU). There is **no per-scene retry**: each driver draws independent candidates and keeps the passers until `n_scenes` are saved or the candidate budget (`n_scenes * CANDIDATE_BUDGET`, 25) is hit. At the strict `OCCLUSION_THRESH=0.9` gate the yield is low (~7% in a small check), so expect many candidates per saved scene.

**Single-GPU batched generation (`generate_dataset_parallel`).** Instead of one scene at a time, allocate `num_worlds` candidate scenes as `num_worlds` collision-isolated Newton **worlds** in one model and run the physics on all of them at once (no job sharding — one process, one GPU):
- `_build_batched_model` samples `num_worlds` **independent** scenes (each its own `_sample_placements` draw — *not* copies of one scene; contrast `build_worlds`/`replicate` in `sim_sampling.py`, which replicates one scene) and adds each as a separate world via `ModelBuilder.add_world` (all stacked at the origin; isolation is by world index, not spacing). With fixed `n_mid`/`n_small` every world has the same 6 dynamic bodies; per-world `{name: global_body_index}` dicts come from the body-count offset captured before each `add_world`.
- `_settle_batched` settles every world in one XPBD loop; per-world rest is read by slicing `body_qd` with each world's indices.
- Validation reuses the single-world gates per world; occlusion is **three batched depth renders** (full scene / target-only / stacked-only) via a `num_worlds`-sized `Camera`, reading per-world depth from `depth_image[w, 0]`.
- Passers are written and batches repeat until `n_scenes` good (or the budget). `DEFAULT_BATCH_WORLDS` sizes the batch to GPU memory (~64 on an 80 GB H100; the 3-pass full-mesh render is the memory peak, so drop it on small cards). This is the path `__main__` runs. The `candidate` column is bumped per batch, so it is a cumulative count of scenes drawn, not a unique per-scene index.

**Prior semantics**
- **Hidden target**: mean = the occluder's center — `(x, y)` of the occluder's settled AABB-centroid, `z` = table top, identity rotation. (Encodes "the hidden object is probably where the thing blocking it sits.")
- **Observed** (occluder + surrounders): mean = their own settled truth.
- Bounds `x/y_min/max` for every object = the table's XY AABB.

**Occlusion / visibility check** (`_occluded_fraction(name)`, generic over any object): render full settled-scene depth vs the named object rendered alone (default `CameraIntrinsics`, full meshes); a silhouette pixel counts as occluded when something is nearer in the full scene by `DEPTH_MARGIN`. The hidden target must be ≥ `OCCLUSION_THRESH` (0.9) occluded; `_visible_fraction = 1 − _occluded_fraction` gates the stacked object's visibility. (The batched path computes the same fraction from per-world depth slices via `_occ_frac`.)

**Physics-interaction probe (resting contact).** Each scene drops one small surrounder onto the hidden block so a *visible* object's settled pose couples (via physics) to the *hidden* target's pose. A stack is accepted only as a genuine resting contact:
- **True contact** — `model.collide` emits a contact for any pair within `shape_contact_margin`, whose Newton default is **0.1 m** (≈10 cm) — far too loose to mean "touching" (a two-box rig confirms boxes 15 cm apart register as "contact"). `_attempt_scene` therefore sets `shape_contact_margin = STACK_CONTACT_MARGIN` (0.01 m) and re-collides before `_contact_pair_exists` (touching ⇒ within ~0.5 cm). The `dot(normal, p1−p0)` gap is *not* reliable (reads 0–5 cm regardless of true gap), hence the tight-margin re-collide.
- **On the top face** — `_rests_on_target` requires the stacked object's lowest world-z within `STACK_REST_Z_TOL` of the target's top (resting on the block, not standing beside it).
- **Stays visible** — `_visible_fraction(stacked) ≥ STACK_VISIBLE_THRESH`. The resting object is the cue, so it must not be buried by the occluder. **This is why the occluder is a height-weighted draw (not always the tallest) and why the tall objects are kept out of the pool**: a 30–40 cm occluder that hides the 3 cm block also buries a short object on it. Removing the tall objects (occluders then 5–18 cm) raised the visible-interaction rate from ~50% to 100% in a 16-scene check, at the cost of more retries.
- Only small/squat surrounders (`STACK_MAX_FOOT` 0.06 m, `STACK_MAX_HEIGHT` 0.16 m) are eligible to be stacked, so they settle on the narrow ~7.7 cm block top instead of toppling.

**Conventions & gotchas (data_gen-specific)**
- **OBJ are Y-up**: library assets export from Blender Y-up; `load_object` rotates to Z-up via `(x,y,z)→(x,−z,y)` (pure rotation; reproduces scene01 geometry). Sizes stay at **native `.obj` scale** — no normalization.
- **Curate the pool to tabletop scale.** Some assets are huge at native scale (`b04_orange_00` ≈ 1.2 m) and topple/eject → every attempt fails. Use small objects.
- **Physics = convex hull, rendering = full mesh.** The settle and the exported USD use convex hulls; the ray-trace sensor *cannot render hulls* (`Unsupported shape geom type: 10`), so the occlusion check and the downstream GT point cloud use `add_shape_mesh` (full visual mesh). Never render a convex-hull-only model.
- **Table collider = box, settle-time only.** Settling uses a solid `add_shape_box` for the table (Pipeline step 2); the exported USD and all rendering keep the full table mesh. ⚠️ The box is **not** baked into the USD, so re-simulating the *exported* USD can tunnel the block through the table again — e.g. the `simulation/view_all_scenes.sh` viewer runs `simulation.py`, which loads the thin mesh with `skip_mesh_approximation=True` and steps physics. To inspect a generated scene, render its static settled poses rather than re-simulating; a re-sim consumer that needs stability must add its own box collider (or stop skipping mesh approximation and author a `boundingCube`/`convexHull` collider on the table).
- **Digit-leading names** can't be USD prim names; `safe_usd_name` prefixes `_` (`9v_battery` → `_9v_battery`) consistently across the prim path **and** all JSON keys, so the reloaded `body_key` leaf matches the keys. (Such objects appear under the sanitized name in truth/priors/makeup.)
- **Quaternions** are canonicalized to the `qw ≥ 0` hemisphere so `truth.json` matches the `add_usd` readback; near-180° rotations stay sign-ambiguous (double cover) — compare rotations, not raw components.
- **Mass**: dynamics settle with `density=DENSITY`; Newton's computed per-body mass is written into the USD (`PhysicsMassAPI`), so in-memory truth and the reloaded USD agree.
- **Rolling friction** is set on dynamics so cans/batteries stop rather than rolling forever (else they never reach `at_rest`).

Tunables are constants at the top of `scene_gen.py`: physics (gravity, density, friction, `SOLVER_ITERS`=32/`SUBSTEPS`, settle frames, `REST_THRESH`); placement (`PLACE_MARGIN`, `OCCLUDER_GAP`, `OCCLUDER_HEIGHT_BIAS`, `P_NEAR`, `P_STACK`, `DROP_LIFT`=0.02); target orientation (`TARGET_BASE_QUAT`); stack acceptance (`STACK_CONTACT_MARGIN`, `STACK_REST_Z_TOL`, `STACK_MAX_FOOT`, `STACK_MAX_HEIGHT`, `STACK_VISIBLE_THRESH`); occlusion (`OCCLUSION_THRESH`=0.9, `DEPTH_MARGIN`); and the oversample/parallel knobs `CANDIDATE_BUDGET` (25, candidate budget = `n_scenes * CANDIDATE_BUDGET`) and `DEFAULT_BATCH_WORLDS` (worlds per batch for `generate_dataset_parallel`).

**Consuming a generated scene** (drop-in for `sim_sampling.py`):
```python
import json
mk = json.load(open("generated_scenes/scene001/data/scene001_makeup.json"))
scene_makeup = Scene_Makeup(static=set(mk["static"]), observed=set(mk["observed"]), hidden=set(mk["hidden"]))
run_importance_sampling(
    "generated_scenes/scene001/data/scene001_physics.usdc",
    "generated_scenes/scene001/data/scene001_priors.json",
    default_camera, scene_makeup, "generated_scenes/scene001/results")
```
The table is a static collider, so it is **not** in `model.body_key` (only dynamics are); every body name is in the makeup's observed/hidden, so `object_collection` won't trip the ground/table assert.

**Verified this build**: USD round-trips (positions exact, rotation ≈0°); `object_collection` consumes generated scenes unmodified. The **box table collider** fixes the stacking-impact penetration — settled targets rest exactly on the table top (`gap ≈ 0`) in both the sequential and batched paths. **Batched `generate_dataset_parallel`** validated end-to-end (3/3 scenes from 42 candidates at `OCCLUSION_THRESH=0.9`, occlusion ≥0.93, targets on-table, artifacts structurally identical to the sequential path); the core multi-world allocate+settle was checked at 4 worlds × 6 bodies with every world's target resting on the table.

---

## Legacy Code

Most of the files previously listed here were **deleted** in the package reorg — `sampling/parallel_mh.py`, `simulation/sampling.py`, `utils/setup.py`, `utils/parallel_builder.py`, and `visualization/scene.py` no longer exist. `sampling/__init__.py` and `properties/__init__.py` are now empty (no broken re-exports), so the import errors documented in earlier versions are gone.

Still present but **not** on the importance-sampling path:
- `simulation/simulation.py` — the re-simulation **viewer**. Loads a scene USD and steps XPBD with the dataset's solver settings (imported from `data_gen.scene_gen` / `configs/solver.py`), recording a `.usdc`. Driven by `simulation/view_all_scenes.sh` and `run_all_scenes.sh`. ⚠️ It re-simulates the thin table mesh (no box collider) — see the data_gen note on table tunnelling; use it to *view*, not to trust re-settled poses.
- `visualization/blender/*`, `visualization/render_pipeline.py`, `visualization/segmentation.py`, `visualization/blender_runner.py`, `visualization/newton_projection.py` — the Blender stimulus-rendering pipeline (separate workflow; not imported by `sim_sampling`).

---

## Known Issues / Next Steps

**Still open**
- **Penetration term is a stub** — `_get_penetration` returns `np.zeros(num_worlds)`, so the `LAMBDA_PENETRATION` factor in the composite is uniform (inert). Implement the sampled-volume metric (see Design Note).
- **Rank-based composite flattens magnitudes** — `physics` and `XYZQProposer.propose` weight by rank, not `exp(score)`, so a smooth penalty only changes the result when it changes ordering.
- **`Experiment` dataclass unused** — declared in `sim_sampling.py` but never referenced.
- **`<scene>_modified_priors.json` is hand-authored** — `sim_sampling` reads the `_modified_` file, but only `<scene>_priors.json` is generated; copy/rename and edit before a run or it `FileNotFoundError`s.
- **Coordinate convention in `_apply_bounds`** — clips X and Y, correct for the Z-up table-top. Confirm priors `x/y_min/max` match the table's actual XY extent.
- **No convergence criterion** — `gibb_sample` runs a fixed `iterations`; no stop rule.
- **No tests** despite `pytest` being a dev dependency. Minimum target: prior JSON parse, `Object_Collection.assign_priors` smoke test, likelihood shape, proposer shape.

**Recently changed**
- **Step 5 is now implemented** — `ImportanceSampler` (`sampling/importance.py`) + the Gibbs loop are wired into `run_importance_sampling`; the run also plots the target scene, attaches truth via `assign_correct`, and exports `final_world.usdc`.
- **Package reorg** — `CameraIntrinsics`/`default_camera` → `configs/camera.py`; the `Camera`s → `visualization/camera.py`; `Scene_Makeup`/`Object_Collection` → `properties/structs.py`; point-cloud/plot/final-world helpers → `utils/plots.py`; XPBD/contact defaults → `configs/solver.py`; composite weights → `configs/likely.py`.
- **Proposers expanded** — `XYProposer` / `XYZQProposer` geometries split from the `NoDecayProposal` / `ExpDecayProposal` schedules; `initial_proposal()` no longer takes `num_worlds`; `object_collection` now takes `num_worlds`.
- **Likelihood is now composite** — `physics` returns a rank-combined visual + penetration + displacement + rotation score (see *Likelihood* and the Design Note).
- **`ImportanceSampler` passes the collection to `physics`** — both call sites now use `physics(self.state, self.objects)`, matching the composite signature (was a one-arg call that raised `TypeError`).

---

## Design Note: Composite Likelihood + Volume-Based Penetration Term (partially implemented)

**Status (`seg_likely`).** The composite is now **partially built**: `ParallelPhysicsLikelihood.physics` already combines four rank-normalized factors (visual match, penetration, forward-sim displacement, forward-sim rotation) with the `LAMBDA_*` weights in `configs/likely.py`. What remains is the **penetration magnitude itself** — `_get_penetration` is a stub returning zeros, so the sampled-volume term described below is the missing piece. (The current combine is by rank, not log-space product; the caveat about ranks flattening magnitudes still applies.)

**Goal.** Originally `ParallelPhysicsLikelihood` returned a single purely-visual `(num_worlds,)` score (3DP3 point-cloud match − baseline). The composite makes it a weighted combination of "expert" factors — conceptually a product summed in log space:

> log L_c(world) = β_v · log L_visual(world) + β_p · log L_phys(world)

Each factor is its own `(num_worlds,)` vector, so the composite is just a weighted sum of vectors. Refactor so components are a list (visual, physics, …) rather than hard-wired — this also makes visual-only vs composite a trivial ablation. The physics factor `log L_phys` is a **physical-plausibility expert**: a config with objects interpenetrating at t=0 is impossible and should be down-weighted.

**Why a *volume* metric (not a contact count / gap).** The dataset is built around **resting contact** — a visible object is *supposed* to touch the hidden target — so correct configs sit at ~0 gap. A binary "any contact ⇒ reject" gate therefore penalizes the *correct* answer; we need a penetration **magnitude with a tolerance band** that reads ~0 for resting and grows with real overlap. `model.collide`'s gap field is unreliable in this rig (see data_gen note: `dot(normal, p1−p0)` reads 0–5 cm regardless of true gap) and its contact *count* over-reports at the default 0.1 m margin, so neither gives a trustworthy magnitude. An *exact* mesh/polytope intersection volume is the right quantity but is too slow / robustness-fragile to run per-world per-iteration.

**The method: sampled (Monte-Carlo) interpenetration volume.** Approximate the overlap volume between each object pair by point-sampling instead of computing it exactly. GPU-parallel, smooth, magnitude-bearing, and cheap (rigid transforms + a max-reduce); sub-ms–low-ms at `num_worlds × ~15 pairs × K~1e3` on an H100.

General algorithm (per importance-sampling evaluation):
1. **Precompute once per object** (independent of pose): K sample points filling the object's volume, expressed in the object's body frame. Convex hulls (the settle/USD geometry) make this easy: sample the hull AABB, keep points inside the hull. Store `points_body[obj]` `(K, 3)` and `vol[obj]`.
2. **Per world, per ordered pair (A, B)** of dynamic bodies (skip non-colliding pairs; optionally include body-vs-table):
   - Transform A's points to world by A's `body_q`, then into B's body frame by `inv(body_q[B])`.
   - **Inside-B test** (convex hull): `inside = all_i(nᵢ · x − dᵢ ≤ 0)` over B's face halfplanes — a matmul + max-reduce. (Non-convex objects: use a precomputed SDF / occupancy grid lookup instead.)
   - `pen_vol(A,B) ≈ mean(inside) · vol(A)`. Symmetrize or just sum over ordered pairs.
3. **Per-world penetration** `V(world) = Σ_pairs pen_vol`. Vectorize the whole thing over `(worlds, pairs, points)` — no Python loop over worlds.
4. **Tolerance band + factor.** Subtract a small allowance for legitimate resting contact, then turn into a Gibbs/Boltzmann factor:
   > log L_phys(world) = −β_p · max(0, V(world) − V_tol)
   `V_tol` absorbs the thin resting overlap; `β_p` sets how hard penetration is penalized. (This is a product-of-experts: penetration treated as an energy, `exp(−βE)`.)

**Caveats to resolve when implementing.**
- **Rank resampler flattens magnitudes.** `proposals.py::propose` weights by *rank*, not `exp(score)`, so a smooth volume penalty only bites when it changes ordering. To use the magnitude as intended, also switch `propose()` to softmax/`exp(score)` weights; otherwise the volume term degenerates toward a gate.
- **Convex-hull sampling is an over-estimate** vs the true (possibly concave) mesh, but it matches the geometry physics already uses, and the penalty only needs to be monotone in real overlap.
- **Per-world bucketing is *not* needed for the sampled-volume path** (you index bodies directly via `Body.allocs[w]`), unlike the `model.collide` route, which pools all worlds into one flat contact buffer with a single global count.
- **`V_tol` calibration**: set it from the typical resting-contact overlap of an accepted dataset scene (the stack probe) so true rests score ~0 and only excess interpenetration is penalized.
- **Alternative considered**: reuse the XPBD solver — step once and measure the correction ‖Δq‖ (overlap → large correction, rest → tiny). Free, but inherits the solver non-determinism logged in the max-likelihood-wander note, so the sampled-volume metric is preferred as the deterministic signal.
