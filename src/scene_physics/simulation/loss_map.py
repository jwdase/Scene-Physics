import json
import os
from dataclasses import dataclass       
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import newton
import numpy as np

from scene_physics.utils.plots import gen_save_point_cloud, build_final_world, plot_target_scene
from scene_physics.properties.structs import Scene_Makeup, object_collection
from scene_physics.likelihood.likelihoods import ParallelPhysicsLikelihood
from scene_physics.sampling.importance import ImportanceSampler
from scene_physics.configs.camera import CameraIntrinsics, default_camera
from scene_physics.visualization.camera import MultiWorldCamera
from scene_physics.simulation.sim_sampling import build_worlds

# Sampler we get to choose
from scene_physics.sampling.proposals import ExpDecayProposal

NUM_WORLDS = int(os.environ.get("NUM_WORLDS", 15))
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", 50))

FIDELITY = 0.01


def run_loop(target, locations, likelihoodf, state, objects):
    x_loc, y_loc = locations       # locations is a np.meshgrid
    x_dim, y_dim = x_loc.shape
    
    # Need to create a general shape
    x_loc, y_loc = x_loc.flatten(), y_loc.flatten()
    padding = -len(x_loc) % NUM_WORLDS
    x_loc, y_loc = np.append(x_loc, [0] * padding), np.append(y_loc, [0] * padding)

    # Need to get correct placing of target
    # Note only iterating over the x, y position
    proposal_buffer = np.zeros((NUM_WORLDS, 7))
    proposal_buffer[:, 2:] = target.correct[2:]
    
    # Save results need to slice [:x_dim * y_dim]
    samples = np.zeros((len(x_loc), 4))

    # Only run the model on physics_state
    for i in range(len(x_loc) // NUM_WORLDS):
        proposal_buffer[:, 0] = x_loc[i * NUM_WORLDS : (i + 1) * NUM_WORLDS]
        proposal_buffer[:, 1] = y_loc[i * NUM_WORLDS : (i + 1) * NUM_WORLDS]

        # Move in the state, then simulate
        state = target.set_positions(state, proposal_buffer)
        samples[i * NUM_WORLDS : (i + 1) * NUM_WORLDS, :] = (
                likelihoodf.non_rank_physics(state, objects)
                )

        print(f"{i + 1} / {len(x_loc) // NUM_WORLDS} Loops Completed")
    
    # Return back to original shape
    final = samples[:x_dim * y_dim]
    final = final.reshape(x_dim, y_dim, 4)

    return final

def gen_surface(target):
    """
    Assumes that target already has priors entered in 
    """

    x_max = target.prior.x_max
    x_min = target.prior.x_min
    y_max = target.prior.y_max
    y_min = target.prior.y_min

    return np.meshgrid(
        np.arange(x_min, x_max, step=FIDELITY),
        np.arange(y_min, y_max, step=FIDELITY)
    )


def gen_map(scene_usd, prior_json, truth_json, intrinsics : CameraIntrinsics, scene_makeup : Scene_Makeup, save_dir : str):
    # Step 0: Plot Target Scene
    plot_target_scene(truth_json, save_dir)

    # Step 1: Get point cloud and save
    point_cloud = gen_save_point_cloud(scene_usd, intrinsics, f"{save_dir}/point_cloud.ply")

    # Step 2: Build our new world
    model, objects = build_worlds(scene_usd, scene_makeup)

    # Step 3: Identify Target
    target = objects[next(iter(scene_makeup.hidden))]       # XXX Assuming only 1 hidden object right now

   # Step 3: Create Likelihood Function
    multiCamera = MultiWorldCamera(intrinsics, model, num_worlds=NUM_WORLDS)
    likelihoodf = ParallelPhysicsLikelihood(multiCamera, point_cloud, model)

    # Step 4: Insert Priors on Shapes
    objects.assign_priors(prior_json, ExpDecayProposal, NUM_EPOCHS, np.random.default_rng(seed=42))

    # Step 5: Feed Correct Values
    objects.assign_correct(truth_json)

    # Step 6: Run simulation
    meshgrid = gen_surface(target)
    state = model.state()

    result = run_loop(target, meshgrid, likelihoodf, state, objects)

    return result

if __name__ == "__main__":
    pass
