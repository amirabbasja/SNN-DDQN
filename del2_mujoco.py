import myosuite
from myosuite.utils import gym

env = gym.make('myoElbowPose1D6MFixed-v0')
env.reset()
model = env.sim.model

# Position limits from joints
print("Joint position limits:")
for i in range(model.njnt):
    print(f"  Joint {i}: {model.jnt_range[i]}")

# Actuator control limits (often used as velocity/torque limits)
print("\nActuator control limits:")
for i in range(model.nu):
    print(f"  Actuator {i}: {model.actuator_ctrlrange[i]}")

# Check what attributes are available
print("\nAvailable model attributes with 'vel' or 'limit':")
print([attr for attr in dir(model) if 'vel' in attr.lower() or 'limit' in attr.lower()])

exit()







import myosuite
from myosuite.utils import gym
import matplotlib.pyplot as plt

# 1. Initialize the environment
env = gym.make('myoElbowPose1D6MFixed-v0')
env.reset()

# 2. Access the MuJoCo model parameters
# Set skybox (top/bottom gradient) and skysq (sky square) to your desired RGBA color
# Example: Setting the background to solid white [R, G, B, Alpha]
env.unwrapped.sim.model.vis.rgba.skybox[:] = [1.0, 1.0, 1.0, 1.0] 
env.unwrapped.sim.model.vis.rgba.skysq[:] = [1.0, 1.0, 1.0, 1.0]

# Optional: If the model uses a textured skybox, you might need to disable it
# env.sim.model.vis.map.skybox = 0

# 3. Render the image
img = env.render(mode='rgb_array')

# Display the image to verify
plt.imshow(img)
plt.axis('off')
plt.show()

env.close()
