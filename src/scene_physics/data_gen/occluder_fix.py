"""Hide a slightly-visible occluded target by sliding its occluder.

A Drop-&-Settle scene (see :mod:`scene_physics.data_gen.scene_gen`) is gated on
the target being at least ``OCCLUSION_THRESH`` (0.9) occluded, so a scene can
pass with up to ~10% of the target still leaking into the camera view. This
module takes such a scene and tries to make the target *fully* hidden by moving
**only the occluder** across the table, leaving every other object exactly as it
was generated.

The move is found by maximizing the very objective the generator uses —
``scene_gen._occluded_fraction`` (full-scene depth vs target-only depth) — over a
table-plane translation ``(dx, dy)`` of the occluder, keeping its orientation and
resting height fixed. The search is biased *forward* (toward the camera, ``-Y``)
because a closer occluder grows in frame and can cover a target a small sideways
slide cannot; the trade-off (parallax can shift the silhouette the wrong way) is
why the offset is searched rather than pushed in a fixed direction.

Each candidate offset is validated for physical stability by re-settling **only
the occluder** against the rest of the scene held static at its generated pose
(``_frozen_settle``): a valid resting placement barely moves (<~1 mm), while one
that interpenetrates a neighbour is shoved centimetres and is rejected. The
accepted output therefore differs from the source scene in the occluder pose
alone, and that pose is a genuine stable rest state.

``fix_scene`` returns a :class:`FixResult` with one of three outcomes:

* ``already``  -- the target is already fully hidden; nothing to do.
* ``hidden``   -- a stable occluder move fully hides the target; artifacts are
  (re)written into ``out_dir`` (truth / priors / makeup / physics USD).
* ``dropped``  -- no reachable, stable translation fully hides the target (the
  occluder is simply too small); the caller should drop the scene.
"""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import warp as wp
import newton

from scene_physics.configs.camera import CameraIntrinsics, default_camera
from scene_physics.data_gen.object_library import load_object
from scene_physics.data_gen import scene_gen as SG
from scene_physics.data_gen.scene_gen import _Placement, _xform

__all__ = ["FixResult", "fix_scene"]

# A target is "fully hidden" when at least this fraction of its silhouette is
# occluded in the depth render. Set just below 1.0 (rather than == 1.0) so a one-
# or two-pixel depth-raster artifact does not by itself drop an otherwise-hidden
# scene; the authoritative "0 visible pixels" check is the downstream Blender
# segmentation render, which the caller uses as the final keep/drop gate.
OCC_TARGET = 0.999

# Occluder translation search (metres, table plane). Forward is -Y (toward the
# camera): the range reaches well forward because tall-but-narrow occluders
# (e.g. jug04) only fully cover the target after a ~0.4 m forward push.
DX_RANGE = (-0.15, 0.15)
DY_RANGE = (-0.40, 0.10)
COARSE_STEP = 0.03
REFINE_HALF = 0.03      # refine within +/- this of the best coarse cell
REFINE_STEP = 0.005

# Stability gate: a re-settled occluder may drift at most this far from its placed
# pose to count as a valid resting placement (a real interpenetration shoves it
# centimetres; a resting touch is sub-millimetre).
STABLE_POS_TOL = 0.01   # metres


@dataclass
class FixResult:
    name: str
    status: str                       # "already" | "hidden" | "dropped"
    occluder: str
    base_occ: float
    best_occ: float
    offset: tuple[float, float]       # (dx, dy) of the accepted pre-settle move
    occluder_pose: np.ndarray | None  # final (settled, canonical) pose written


def _load_scene(scene_dir: Path):
    """Rebuild the dynamic objects of a scene from its truth + makeup JSON.

    Returns ``(table, placements, index, occluder, surrounders, target, masses)``
    where ``placements`` excludes the static table and ``masses`` is the per-body
    mass array (indexed like ``index``), read from a one-off settle model so the
    rewritten USD carries the same masses the generator would.
    """
    data = scene_dir / "data"
    name = scene_dir.name
    truth = json.loads((data / f"{name}_truth.json").read_text())
    makeup = json.loads((data / f"{name}_makeup.json").read_text())

    table_name = makeup["static"][0]
    occluder = makeup["occluder"]
    target = makeup["target"]
    surrounders = [n for n in makeup["observed"] if n != occluder]
    table = load_object(table_name)

    placements = [
        _Placement(n, load_object(n), np.asarray(p, dtype=float))
        for n, p in truth.items()
        if n != table_name
    ]
    index = {pl.name: i for i, pl in enumerate(placements)}

    # Masses are pose-independent; build the model once just to read them so the
    # rewritten bodies keep the generator's density-derived masses.
    model, _ = SG._build_model(table, placements)
    masses = model.body_mass.numpy()
    del model
    gc.collect()
    return table, placements, index, occluder, surrounders, target, masses


def _occluder_search(table, placements, index, occluder, target, intr):
    """Search occluder (dx, dy) maximizing target occlusion (target-depth cached).

    Returns ``(candidates, max_occ)`` where ``candidates`` is the list of
    ``(occ, dx, dy)`` reaching ``OCC_TARGET`` (on-table only), sorted by ascending
    move distance so the least-disturbing full-occlusion move is tried first, and
    ``max_occ`` is the best occlusion seen anywhere in the search (reported when a
    scene is dropped, to show how close the occluder could get).
    """
    occ_pl = placements[index[occluder]]
    base_pose = occ_pl.pose.copy()

    # Target-only depth is invariant to occluder moves -> render it once.
    tgt_pl = placements[index[target]]
    depth_obj = SG._render_depth_of([(tgt_pl.obj, tgt_pl.pose)], intr)
    obj_mask = (depth_obj > 0) & (depth_obj < intr.max_depth)
    n_obj = int(obj_mask.sum())
    if n_obj == 0:
        return [], 0.0

    items = [(pl.obj, pl.pose) for pl in placements]  # mutated in place per eval
    occ_i = index[occluder]

    def occ_at(dx, dy):
        pose = base_pose.copy()
        pose[0] += dx
        pose[1] += dy
        if not SG._on_table(pose, occ_pl.obj, table):
            return None
        items[occ_i] = (occ_pl.obj, pose)
        depth_full = SG._render_depth_of(items, intr, table=table)
        occluded = obj_mask & (depth_full > 0) & (depth_full < depth_obj - SG.DEPTH_MARGIN)
        return float(occluded.sum()) / n_obj

    def grid(dx_vals, dy_vals):
        out = []
        for dx in dx_vals:
            for dy in dy_vals:
                f = occ_at(round(float(dx), 4), round(float(dy), 4))
                if f is not None:
                    out.append((f, round(float(dx), 4), round(float(dy), 4)))
        return out

    coarse = grid(
        np.arange(DX_RANGE[0], DX_RANGE[1] + 1e-9, COARSE_STEP),
        np.arange(DY_RANGE[0], DY_RANGE[1] + 1e-9, COARSE_STEP),
    )
    best = max(coarse, key=lambda t: t[0]) if coarse else (0.0, 0.0, 0.0)

    # Refine around the best coarse cell to convert near-misses into exact cover.
    fine = grid(
        np.arange(best[1] - REFINE_HALF, best[1] + REFINE_HALF + 1e-9, REFINE_STEP),
        np.arange(best[2] - REFINE_HALF, best[2] + REFINE_HALF + 1e-9, REFINE_STEP),
    )

    all_pts = coarse + fine
    max_occ = max((p[0] for p in all_pts), default=0.0)
    candidates = sorted(
        (p for p in all_pts if p[0] >= OCC_TARGET),
        key=lambda t: np.hypot(t[1], t[2]),  # least-disturbing move first
    )
    return candidates, max_occ


def _frozen_settle(table, placements, index, occluder, occ_pose):
    """Settle ONLY the occluder (dynamic) against the rest of the scene held
    static at its generated pose. Returns ``(settled_pose, at_rest, dpos)``.

    The table is a static box (its mesh is a thin shell that lets dropped objects
    tunnel; the box gives an un-tunnelable top face at the same height) and every
    non-occluder object is a static convex-hull collider at its truth pose, so the
    scene cannot move -- only the occluder can. A valid resting placement barely
    drifts; an interpenetrating one is pushed out by ``dpos`` centimetres.
    """
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=SG.GRAVITY)
    b.add_ground_plane()

    scfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu=SG.MU, restitution=SG.RESTITUTION)
    half = 0.5 * (table.aabb_max - table.aabb_min)
    center = 0.5 * (table.aabb_max + table.aabb_min)
    b.add_shape_box(
        body=-1,
        xform=wp.transform(
            (float(center[0]), float(center[1]), float(center[2])), wp.quat_identity()
        ),
        hx=float(half[0]), hy=float(half[1]), hz=float(half[2]), cfg=scfg,
    )
    for pl in placements:
        if pl.name == occluder:
            continue
        b.add_shape_convex_hull(body=-1, xform=_xform(pl.pose), mesh=pl.obj.mesh, cfg=scfg)

    dcfg = newton.ModelBuilder.ShapeConfig(
        density=SG.DENSITY, mu=SG.MU, restitution=SG.RESTITUTION,
        rolling_friction=SG.ROLL_FRICTION, torsional_friction=SG.TORSION_FRICTION,
    )
    occ_obj = placements[index[occluder]].obj
    bi = b.add_body(xform=_xform(occ_pose), key=occluder)
    b.add_shape_convex_hull(body=bi, mesh=occ_obj.mesh, cfg=dcfg)

    model = b.finalize()
    _state, settled, at_rest = SG._settle(model)
    settled_pose = settled[0].copy()
    dpos = float(np.linalg.norm(settled_pose[:3] - np.asarray(occ_pose)[:3]))
    del model
    gc.collect()
    return settled_pose, at_rest, dpos


def _occ_at_pose(table, placements, index, occluder, target, occ_pose, intr):
    """Occluded fraction of the target with the occluder at ``occ_pose``."""
    items = [
        (pl.obj, occ_pose if pl.name == occluder else pl.pose) for pl in placements
    ]
    depth_full = SG._render_depth_of(items, intr, table=table)
    tgt_pl = placements[index[target]]
    depth_obj = SG._render_depth_of([(tgt_pl.obj, tgt_pl.pose)], intr)
    return SG._occ_frac(depth_full, depth_obj, intr.max_depth)


def fix_scene(
    src_dir: str | Path,
    out_dir: str | Path,
    intrinsics: CameraIntrinsics = default_camera,
) -> FixResult:
    """Try to fully hide the target of one scene by moving its occluder.

    ``src_dir`` is the generated scene (read-only); on a ``hidden`` outcome the
    rewritten artifacts are written into ``out_dir`` (which should already hold a
    copy of the scene, so ``results/`` etc. carry over). ``already`` and
    ``dropped`` write nothing. The viewpoint must match the one the scene was
    generated against (the experiment's camera).
    """
    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    name = src_dir.name

    table, placements, index, occluder, surrounders, target, masses = _load_scene(src_dir)

    # Cheap base measurement first: an already-hidden scene skips the search.
    base_pose = placements[index[occluder]].pose.copy()
    base_occ = _occ_at_pose(table, placements, index, occluder, target, base_pose, intrinsics)
    if base_occ >= OCC_TARGET:
        return FixResult(name, "already", occluder, base_occ, base_occ, (0.0, 0.0), None)

    candidates, max_occ = _occluder_search(table, placements, index, occluder, target, intrinsics)

    # Try full-occlusion offsets, least-disturbing first, until one is stable.
    for best_occ, dx, dy in candidates:
        placed = placements[index[occluder]].pose.copy()
        placed[0] += dx
        placed[1] += dy
        settled_pose, at_rest, dpos = _frozen_settle(table, placements, index, occluder, placed)
        if not at_rest or dpos > STABLE_POS_TOL:
            continue
        if not SG._on_table(settled_pose, placements[index[occluder]].obj, table):
            continue
        # The tiny settle can nudge occlusion; require it still fully hides.
        final_occ = _occ_at_pose(table, placements, index, occluder, target, settled_pose, intrinsics)
        if final_occ < OCC_TARGET:
            continue

        # Accept: write artifacts with the occluder at its settled pose, every
        # other object byte-identical to the source scene.
        placements[index[occluder]].pose = settled_pose
        settled = np.array([pl.pose for pl in placements])
        SG._write_artifacts(
            out_dir, name, table, placements, settled, index, masses,
            occluder, surrounders, target,
        )
        return FixResult(name, "hidden", occluder, base_occ, final_occ, (dx, dy), settled_pose)

    # No reachable+stable full-occlusion move; report the best occlusion seen.
    return FixResult(name, "dropped", occluder, base_occ, max_occ, (0.0, 0.0), None)
