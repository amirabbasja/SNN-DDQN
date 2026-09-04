from myosuite.utils import gym
import numpy as np
import mujoco, time
import numpy as np
import myosuite
import pandas as pd
import numpy as np
from PIL import Image
import imageio
import matplotlib.pyplot as plt

# Set true to only display the environment
onlyDisplay = False
startingTheta = 1.9 # None for random - min 0 | max 2.2689
startingOmega = 0 # None for random

env = gym.make('myoElbowPose1D6MFixed-v0')
env.reset()


sim = env.unwrapped.sim

if startingTheta:
    sim.data.qpos[:] = startingTheta
if startingOmega: 
    sim.data.qvel[:] = startingOmega

if startingTheta or startingOmega: 
    sim.forward()

startingObs = np.array([0 ,*env.get_obs_vec()])

# 1. Call render ONCE to ensure the viewer window is initialized in the background
env.mj_render()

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

try:
    if onlyDisplay:
        print("Simulation running... Close the window or press Ctrl+C to stop.")
        
        while True:
            # Step the physics (optional, but good for keeping the environment alive)
            env.step(np.zeros(mj_model.nu)) 
            
            # Update the visualizer
            env.mj_render()
            
            # Optional: Add a tiny sleep to reduce CPU usage
            time.sleep(0.01)
except KeyboardInterrupt:
    print("Closing...")
    env.close()
# ---------------------------------------------------



_frm = env.sim.renderer.render_offscreen(
        width=300,
        height=400,
        camera_id=0
    )
img = Image.fromarray(_frm)
img.save("plt_starting_position.png")


frames = []
lstObs = []
lstObs.append(startingObs)
# --- START THE SIMULATION (MYOSUITE SPECIFIC) ---
# Run the simulation loop
for i in range(300):
    # env.mj_render()
    activation = i * 0.02 if i * 0.02 <= 1 else 1
    
    # Take a random action
    obs, reward, terminated, truncated, info = env.step(np.array([activation, 0, 0, 0, 0, 0.0]))
    lstObs.append(np.insert(obs, 0, base_env.sim.data.time))
    frame = env.sim.renderer.render_offscreen(
        width=640,
        height=480,
        camera_id=0
    )
    frames.append(frame)
env.close()
imageio.mimsave("plt_simulation.gif", frames, fps=30)
# ---------------------------------------------------

# --- PLOT ---
df = pd.DataFrame(lstObs, columns = ["time", "theta", "omega", "err", *muscle_names])

plt.plot(df.time, df.theta)
plt.title("Theta")
plt.savefig("plt_Theta_time.png")
plt.clf()

plt.plot(df.time, df.omega)
plt.title("Omega")
plt.savefig("plt_Omega_time.png")
plt.clf()


signals = df.columns[4:]   # everything except "time"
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
plt.savefig("plot_muscle_activations.png")
plt.close()



# ---------------------------------------------------



