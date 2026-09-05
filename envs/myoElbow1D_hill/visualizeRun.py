
import os
os.environ["MUJOCO_GL"] = "egl"          # use GPU headless (preferred if NVIDIA GPU available)
os.environ["PYOPENGL_PLATFORM"] = "egl"  # keeps PyOpenGL in sync

from zipfile import Path
from myosuite.utils import gym
import time, os, pickle, torch, imageio
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from myoElbow1D_hill import myoElbow1D_hill, registerEnv



# Make a directory for saving the images
script_location = os.path.dirname(os.path.abspath(__file__))
saveLocation = os.path.join(script_location,"dump")
if not os.path.exists(saveLocation):
    os.mkdir(saveLocation)


runNumber = 1
file_path = f'runs_data/{runNumber}/actions.pkl'
mainFilePath = f"/home/abbas/Desktop/Codes/SNN-DDQN/runs_data/{runNumber}/SNN_PPO_0.003_0.2_10_0.99_1_maxSeed_10000.pth"

# Open the file in binary read mode ('rb') 
with open(file_path, 'rb') as file:
    # Load the data from the file
    loaded_data = pickle.load(file)

with open(mainFilePath, 'rb') as file:
    # Load the data from the file
    mainFile = torch.load(file, weights_only=False)

epNumber = 2   # The number of the episode


runData = loaded_data[epNumber]
extendedRunData = mainFile["train_history"][epNumber]
print("Run Data:", runData)
print("Episode:", extendedRunData["episode"])
print("Won:", extendedRunData["isWon"])
print("State:", extendedRunData["state"])
print("Timesteps:", extendedRunData["timesteps"])
print("Points:", extendedRunData["points"])

kwargs = {
    "target": 1.74533,
    "suitableThetaRange": [1.6580635, 1.8325965],
    "suitableOmegaRange": [-0.01, 0.01],
    "activeTendons": ["BRA", "TRIlat"],
    "rewardWeights": {
        "shaping": 1,
        "distance": -0.1,
        "velocity": -0.1,
        "step": -0.1,
        "inRange": 1,
        "inRangeTheta": 1,
        "inRangeThetaDot": 0,
        "termination_success": 50,
        "termination_failure": 10,
        "truncation": 0
    },
    "activationStep": 0.01
}

registerEnv(**kwargs)
env = gym.make('myoElbow1D_hill', **kwargs)
env.reset(seed=runData["seed"])
print("Seed:", env.reset(seed=runData["seed"]))
print("State:", env.unwrapped.state)
print("Observations:", env.unwrapped.get_obs_dict(env.unwrapped.sim))

sim = env.unwrapped.sim

if env.unwrapped.state[0]:
    sim.data.qpos[:] = env.unwrapped.state[0]
if env.unwrapped.state[1]: 
    sim.data.qvel[:] = env.unwrapped.state[1]

if env.unwrapped.state[0] or env.unwrapped.state[1]: 
    sim.forward()

startingObs = np.array([0 ,*env.unwrapped.get_obs_vec()])

# 1. Call render ONCE to ensure the viewer window is initialized in the background
env.unwrapped.mj_render()

# 2. Access the unwrapped environment
base_env = env.unwrapped
mj_model = base_env.sim.model

xlmString = base_env.sim.model.get_xml()
with open("model.xml", "w") as f:
    f.write(xlmString)

# --- MODIFY CAMERA VIEWPOINT (MYOSUITE SPECIFIC) ---
# We use a try/except block to safely find the MyoSuite camera
try:
    cam = base_env.sim.renderer._window.cam
except AttributeError:
    cam = base_env.sim.renderer.viewer.cam

# Set the camera parameters
cam.azimuth = 0      # Horizontal angle in degrees
cam.elevation = 0    # Vertical angle in degrees
cam.distance = 1.5       # Zoom level (Distance from target)

# Set the X, Y, Z target position the camera is looking at
cam.lookat[0] = 0.0      # $X$ coordinate
cam.lookat[1] = -0.14      # $Y$ coordinate
cam.lookat[2] = 1.2      # $Z$ coordinate (height)
# ---------------------------------------------------




# --- Print the action space muscle names (MYOSUITE SPECIFIC) ---
muscle_names = [mj_model.id2name(i, 'actuator') for i in range(mj_model.nu)]

print("Action space:")
for i, name in enumerate(muscle_names):
    print(f"  Index {i}: {name}")
# ---------------------------------------------------






# --- MODIFY OBJECTS (MYOSUITE SPECIFIC) ---
for i in range(mj_model.ngeom):
    geom_name = mj_model.geom(i).name
    if i in [0, 1,2,3]:
        mj_model.geom(i).rgba[3] = 0.0

# 1. Call render ONCE to ensure the viewer window is initialized in the background
# env.mj_render()
# ---------------------------------------------------



_frm = env.unwrapped.sim.renderer.render_offscreen(
        width=300,
        height=400,
        camera_id=0
    )
img = Image.fromarray(_frm)
img.save("plt_starting_position.png")


frames = []
lstObs = []
rewards = []
lstObs.append(startingObs)
# --- START THE SIMULATION (MYOSUITE SPECIFIC) ---
# Run the simulation loop
for action in runData["actions"]:
    # env.mj_render()
    
    # Take a random action
    obs, reward, terminated, truncated, info = env.step(action)
    rewards.append(reward)
    tmp = env.unwrapped.get_obs_dict(env.unwrapped.sim)
    lstObs.append(np.array([base_env.sim.data.time, *[*tmp["qpos"], *tmp["qvel"], *tmp["act"] ], *obs]))
    frame = base_env.sim.renderer.render_offscreen(
        width=640,
        height=480,
        camera_id=0
    )
    frames.append(frame)

print("Episode reward:", np.array(rewards).sum())

# # Save a gif for the simulation
imageio.mimsave(os.path.join(saveLocation,"plt_simulation.gif"), frames, fps=30)
# ---------------------------------------------------


# --- PLOT ---
df = pd.DataFrame(lstObs, columns = ["time", "theta", "omega", *muscle_names, "thetaError", "omegaError"])
plt.plot(df.time, df.theta)
plt.title("Theta")
plt.savefig(os.path.join(saveLocation,"plt_Theta_time.png"))
plt.clf()

plt.plot(df.time, df.omega)
plt.title("Omega")
plt.savefig(os.path.join(saveLocation,"plt_Omega_time.png"))
plt.clf()


signals = df.columns[3:-2]   # everything except "time"
time = df["time"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for ax, col in zip(axes, signals):
    ax.plot(time, df[col])
    ax.set_title(col)
    ax.grid(True)
    ax.set_ylim([-1,1])
for ax in axes[len(signals):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(saveLocation,"plot_muscle_activations.png"))
plt.close()



# ---------------------------------------------------




