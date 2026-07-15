"""ParallelPhysicsLikelihood must treat the scene state as read-only.

The Gibbs loop in sampling/importance.py re-scores the *same* state object
every iteration, and the proposers (Dynamic.propose) are meant to be the only
writers of body_q. If a likelihood call wrote into the scene — or rebound one
of its warp arrays — the sampler's bookkeeping (elite carrying, Dynamic.best,
the per-object position history) would drift silently. These tests pin the
read-only contract for the public scoring surface:

    still(scene)             render as-placed + score
    run_simulation(scene)    forward XPBD rollout
    physics(scene, objects)  composite rank likelihood (calls both above)

The scene is built programmatically (two dynamic boxes over a ground plane),
so no generated dataset on disk is required. The hidden box is lifted off the
ground and offset per world, so the forward sim genuinely moves bodies: if
run_simulation's ping-pong buffers aliased the caller's state, the comparison
could not pass by luck.

Run on a CUDA box:  uv run pytest tests/test_likelihood_no_mutation.py -v -m gpu
"""

import os

# No XLA preallocation BEFORE importing the GPU stack.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

import newton

from scene_physics.configs.camera import CameraIntrinsics
from scene_physics.configs.solver import DENSITY
from scene_physics.likelihood.likelihoods import ParallelPhysicsLikelihood
from scene_physics.properties.structs import Scene_Makeup, object_collection
from scene_physics.visualization.camera import MultiWorldCamera

NUM_WORLDS = 4

# Short rollout: the read-only contract is independent of frame count.
FRAMES = 10
EVAL_EVERY = 10

# Small render keeps the tiled camera cheap; viewpoint matches default_camera.
INTRINSICS = CameraIntrinsics(width=160, height=120, fov_degree=60)


def _blueprint() -> newton.ModelBuilder:
    """One world: a 'hidden' and an 'observed' dynamic box above the ground."""
    cfg = newton.ModelBuilder.ShapeConfig(density=DENSITY)
    bp = newton.ModelBuilder(up_axis=newton.Axis.Z)

    hidden = bp.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()),
        key="box_hidden",
    )
    bp.add_shape_box(body=hidden, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)

    observed = bp.add_body(
        xform=wp.transform(wp.vec3(0.25, 0.0, 0.08), wp.quat_identity()),
        key="box_observed",
    )
    bp.add_shape_box(body=observed, hx=0.04, hy=0.04, hz=0.08, cfg=cfg)
    return bp


@pytest.fixture(scope="module")
def env():
    """Model / objects / likelihood built once for the module (mirrors build_worlds)."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    builder.replicate(_blueprint(), NUM_WORLDS, spacing=(0.0, 0.0, 0.0))
    model = builder.finalize()

    makeup = Scene_Makeup(observed={"box_observed"}, hidden={"box_hidden"})
    objects = object_collection(model, makeup, NUM_WORLDS)

    camera = MultiWorldCamera(INTRINSICS, model, num_worlds=NUM_WORLDS)
    # jnp.array copies: the target must not alias the camera's reusable buffers.
    target = jnp.array(camera.render(model.state())[0])

    likelihood = ParallelPhysicsLikelihood(
        camera, target, model, frames=FRAMES, eval_every=EVAL_EVERY
    )
    return model, objects, likelihood


@pytest.fixture
def scene(env):
    """Fresh state with the hidden box lifted and spread across worlds.

    Lifting guarantees the rollout moves bodies (a drop), so a solver that
    wrote back into this state could not pass unnoticed; per-world offsets
    make every world's row distinct.
    """
    model, objects, _ = env
    scene = model.state()

    hidden = objects["box_hidden"]
    q = scene.body_q.numpy()
    q[hidden.allocs, 0] += np.linspace(-0.10, 0.10, NUM_WORLDS)
    q[hidden.allocs, 2] += 0.05
    scene.body_q = wp.array(q, dtype=wp.transformf, device=scene.body_q.device)
    return scene


def _wp_arrays(state):
    """Every warp array hanging off the state (body_q, body_qd, body_f, ...)."""
    return {name: arr for name, arr in vars(state).items() if isinstance(arr, wp.array)}


CALLS = {
    "still": lambda lik, scene, objs: lik.still(scene),
    "run_simulation": lambda lik, scene, objs: lik.run_simulation(scene),
    "physics": lambda lik, scene, objs: lik.physics(scene, objs),
}


@pytest.mark.gpu
@pytest.mark.parametrize("call", list(CALLS))
def test_call_does_not_mutate_scene(env, scene, call):
    """Contents and identity of every scene array survive the call bit-exactly."""
    _, objects, likelihood = env

    refs = _wp_arrays(scene)
    values = {name: arr.numpy().copy() for name, arr in refs.items()}

    CALLS[call](likelihood, scene, objects)
    wp.synchronize()

    after = _wp_arrays(scene)
    assert after.keys() == refs.keys(), f"{call} added/removed scene arrays"
    for name in refs:
        assert after[name] is refs[name], f"{call} rebound scene.{name}"
        np.testing.assert_array_equal(
            after[name].numpy(),
            values[name],
            err_msg=f"{call} wrote to scene.{name}",
        )


@pytest.mark.gpu
def test_run_simulation_returns_independent_state(env, scene):
    """The settled state must not alias the input: the next rollout reuses the
    returned buffers, so any aliasing would mutate the caller's scene later."""
    _, _, likelihood = env
    settled = likelihood.run_simulation(scene)
    assert settled is not scene
    assert settled.body_q.ptr != scene.body_q.ptr
