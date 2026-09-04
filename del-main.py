from myosuite.utils import gym
import numpy as np
import mujoco, time
import numpy as np
import myosuite
import numpy as np
from envs.myoElbow1D_hill.myoElbow1D_hill import myoElbow1D_hill, registerEnv
from utils import checkAndImportFunction

# Set true to only display the environment
onlyDisplay = False
registerEnv()
env = gym.make('myoElbow1D_hill')
env.reset(seed=1)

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
env.mj_render()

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






# --- START THE SIMULATION (MYOSUITE SPECIFIC) ---
# Run the simulation loop
for _ in range(1000):
    env.mj_render()
    
    # Take a random action
    obs, reward, done, info, _ = env.step(np.array([0,-1]))
    # print(env.get_obs_dict(env.sim))

env.close()
# ---------------------------------------------------

# from myosuite.utils import gym
# import numpy as np
# import mujoco, time
# import numpy as np
# import myosuite
# import numpy as np

# # Set true to only display the environment
# onlyDisplay = True
# env = gym.make('myoElbowPose1D6MFixed-v0')
# env.reset(seed=1)

# # 1. Call render ONCE to ensure the viewer window is initialized in the background
# env.mj_render()

# # 2. Access the unwrapped environment
# base_env = env.unwrapped
# mj_model = base_env.sim.model

# xlmString = base_env.sim.model.get_xml()
# with open("model.xml", "w") as f:
#     f.write(xlmString)

# # --- MODIFY CAMERA VIEWPOINT (MYOSUITE SPECIFIC) ---
# # We use a try/except block to safely find the MyoSuite camera
# try:
#     cam = base_env.sim.renderer._window.cam
# except AttributeError:
#     cam = base_env.sim.renderer.viewer.cam

# # Set the camera parameters
# cam.azimuth = 0      # Horizontal angle in degrees
# cam.elevation = 0    # Vertical angle in degrees
# cam.distance = 1.5       # Zoom level (Distance from target)

# # Set the X, Y, Z target position the camera is looking at
# cam.lookat[0] = 0.0      # $X$ coordinate
# cam.lookat[1] = -0.14      # $Y$ coordinate
# cam.lookat[2] = 1.2      # $Z$ coordinate (height)
# # ---------------------------------------------------






# # --- Print the action space muscle names (MYOSUITE SPECIFIC) ---
# muscle_names = [mj_model.id2name(i, 'actuator') for i in range(mj_model.nu)]

# print("Action space:")
# for i, name in enumerate(muscle_names):
#     print(f"  Index {i}: {name}")
# # ---------------------------------------------------






# # --- MODIFY OBJECTS (MYOSUITE SPECIFIC) ---
# for i in range(mj_model.ngeom):
#     geom_name = mj_model.geom(i).name
#     if i in [0, 1,2,3]:
#         mj_model.geom(i).rgba[3] = 0.0

# # 1. Call render ONCE to ensure the viewer window is initialized in the background
# env.mj_render()

# try:
#     if onlyDisplay:
#         print("Simulation running... Close the window or press Ctrl+C to stop.")
        
#         while True:
#             # Step the physics (optional, but good for keeping the environment alive)
#             env.step(np.zeros(mj_model.nu)) 
            
#             # Update the visualizer
#             env.mj_render()
            
#             # Optional: Add a tiny sleep to reduce CPU usage
#             time.sleep(0.01)
# except KeyboardInterrupt:
#     print("Closing...")
#     env.close()
# # ---------------------------------------------------






# # --- START THE SIMULATION (MYOSUITE SPECIFIC) ---
# # Run the simulation loop
# for _ in range(1000):
#     env.mj_render()
    
#     # Take a random action
#     obs, reward, done, info, _ = env.step(np.array([0, 0, 0, 0, 0, 0.0]))

# env.close()
# # ---------------------------------------------------
