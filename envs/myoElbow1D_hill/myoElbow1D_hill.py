from myosuite.envs.myo.myobase.pose_v0 import PoseEnvV0
from myosuite.utils import gym
import myosuite
import os
import re
import tempfile
from pathlib import Path
from gymnasium import spaces
import numpy as np

register = gym.register
currentDir = Path(__file__).resolve().parent
xmlTemplatePath = currentDir / 'assets' / 'myoElbow1D_hill.xml'

def _resolved_model_path():
    """
    Added to update the hardcoded myosuite install location in thew xml file 
    with the correct installation location of myosuite. We added this so the
    environment could be used on any machine with any package installation
    location
    """

    myo_sim_dir = Path(myosuite.__file__).resolve().parent / 'simhive' / 'myo_sim'
    if not myo_sim_dir.exists():
        raise FileNotFoundError(f"Could not locate myosuite assets at {myo_sim_dir}")

    xml_text = xmlTemplatePath.read_text()
    xml_text = re.sub(r'/[^"\n]*?/myosuite/simhive/myo_sim/?', f"{myo_sim_dir.as_posix()}/", xml_text)

    resolved_xml_path = Path(tempfile.gettempdir()) / 'myoElbow1D_hill.resolved.xml'
    resolved_xml_path.write_text(xml_text)
    return str(resolved_xml_path)


# Register the env
print("Registering custom env to gymnasium:> myoElbow1D_hill")

def registerEnv(**kwargs):
    if not "target" in kwargs:
        raise ValueError("target angle should be passed into registerEnv for it to be registered")
    
    if not "activeTendons" in kwargs:
        raise ValueError("activeTendons should be passed into registerEnv for it to be registered, should be a list of tendon names")
    
    if not (0 < kwargs["target"] < 2.2689):
        raise ValueError("Target angle should be in range (0,2.2689)")
    
    try:
        register(id='myoElbow1D_hill',
            entry_point = __name__ + ':myoElbow1D_hill', # where to find the new Environment Class  ,
            max_episode_steps=kwargs.get("maxStepNumber", 1000),
            kwargs={
                "maxStepNumber": kwargs.get("maxStepNumber", 1000),
                "model_path": _resolved_model_path(), # where the xml file of the environment is located
                "target_jnt_range": {
                    "r_elbow_flex": (kwargs["target"], kwargs["target"]),
                },# this is used in the setup to define the goal e.g. random position of the team between 0.1 and 0.2 in the x coordinates
                "viz_site_targets": ("wrist",),
                "normalize_act": True, # if to use normalized actions using a sigmoid function.
                "pose_thd": 0.175,
                "reset_type": "random",
                "activeTendons": kwargs["activeTendons"],
            },
        )
    except Exception as ex:
        print(f"Error registering the environment: {ex}")

class myoElbow1D_hill(PoseEnvV0):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.kwargs = kwargs
        
        # All supported tendons in the model, which can be used for validation of the specified activeTendons in kwargs
        tendonNames = [self.unwrapped.sim.model.id2name(i, 'actuator') for i in range(self.unwrapped.sim.model.nu)]
        self.nAllTendons = len(tendonNames)

        if "activeTendons" in kwargs:
            for tendon in kwargs["activeTendons"]:
                if tendon not in tendonNames:
                    raise ValueError(f"Tendon '{tendon}' specified in activeTendons is not found in the model's actuators. Available tendons: {tendonNames}")    
            
            self.activeTendons = kwargs["activeTendons"]
            self.nActiveTendons = len(self.activeTendons)
            self.activeTendonIDXs = [tendonNames.index(_tendon) for _tendon in self.activeTendons]
        else:
            raise ValueError("activeTendons must be specified in kwargs")

        # Define maximum acceptable theta range
        self.thetaRange = self.unwrapped.sim.model.jnt_range[0] # self.sim
        self.thetaMin = self.thetaRange[0]
        self.thetaMax = self.thetaRange[1]

        # Define the target
        if not "target" in kwargs:
            raise ValueError("target not specified")
        target = kwargs["target"]
        self.target = target
        
        # Suitable theta range
        if not "suitableThetaRange" in kwargs:
            raise ValueError(f"suitableThetaRange not present in arguments")
        else:
            self.suitableThetaRange = kwargs["suitableThetaRange"]
        
        # Suitable omega range
        if not "suitableOmegaRange" in kwargs:
            raise ValueError(f"suitableOmegaRange not present in arguments")
        else:
            self.suitableOmegaRange = kwargs["suitableOmegaRange"]
            
        # Reward weights - should be passed in kwargs, expected keys: distance, velocity, step, inRange,
        # inRangeTheta, inRangeThetaDot, termination_success, termination_failure, truncation, shaping
        if not "rewardWeights" in kwargs:
            raise ValueError(f"rewardWeights not present in arguments")
        
        # Set target velocity
        self.targetVelocity = 0
        
        self.targetArray = np.array([self.target, self.targetVelocity], dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([-np.inf, -np.inf] + [0.0] * self.nActiveTendons, dtype=np.float32),
            high=np.array([np.inf, np.inf] + [1.0] * self.nActiveTendons, dtype=np.float32),
            dtype=np.float32,
        )
        self.nObservationSpace = self.observation_space.shape
        
        # Set target in range steps - default is 10 steps
        self.targetStepsInRange = 10
        if "targetStepsInRange" in kwargs:
            self.targetStepsInRange = kwargs["targetStepsInRange"]
        else:
            print("Warning: targetStepsInRange not specified, falling back to default")
        
        # Necessary parameters for reward calculation
        self._stepsInRange = 0                                                                  # For storing the step numbers that the agent is in suitable range
        self.nActions = self.nActiveTendons * 2 + 1                                             # Increase/Decrease each tendon activation + Do nothing
        self.initialized = True                                                                 # To check if the environment is initialized
        self.state = np.array([0, 0], dtype=np.float32)                                         # To store the current state of the environment (theta, thetaDot)
        self.maxStepNumber = kwargs["maxStepNumber"] if "maxStepNumber" in kwargs else 1000     # Maximum step number in an episode, after which the episode will be truncated
        self._stepNum = 0                                                                       # To store the current step number in the episode
        self.weights = kwargs["rewardWeights"]                                                  # Dictionary of reward weights
        self.prevShapingReward = self.__shapingReward()                                         # Unscaled shaping potential of the previous state
        self.episodeEndHistory = []                                                             # To store the history of episode ends (success or failure) for calculating win ratio
        self.activationStep = kwargs["activationStep"]                                          # The amount if increment when changing activation
        self.allTendonActivations = np.zeros((self.nAllTendons,), dtype=np.float32)              # Stored activation commands in model actuator order
        
        self.accumulatedRewards = {                                                             # DEBUG - To store the accumulated rewards for debugging and analysis
            "accumulatedDistanceReward": self.__distanceReward(self.target - self.state[0]) * self.weights["distance"],
            "accumulatedVelocityReward": self.__velocityReward(self.targetVelocity - self.state[1]) * self.weights["velocity"],
            "accumulatedShapingReward": 0,
            "accumulatedStep": 0,
            "accumulatedInRangeReward": 0,
            "accumulatedInRangeReward_theta": 0,
            "accumulatedInRangeReward_thetaDot": 0,
            "accumulatedTerminationReward_success": 0,
            "accumulatedTerminationReward_failure": 0,
            "accumulatedRelativeShapingReward": 0,
            "accumulatedTruncationReward": 0,
            "accumulatedRewardSum": 0
        }
        self.stepWiseParams = {                                                                 # DEBUG - To store the step-wise reward components for debugging and analysis
            "distanceReward": self.__distanceReward(self.target - self.state[0]) * self.weights["distance"],
            "velocityReward": self.__velocityReward(self.targetVelocity - self.state[1]) * self.weights["velocity"],
            "shapingReward": 0,
            "inRangeReward": 0,
            "inRangeReward_theta": 0,
            "inRangeReward_thetaDot": 0,
            "terminationReward_success": 0,
            "terminationReward_failure": 0,
            "relativeShapingReward": 0,
            "truncationReward": 0,
            "rewardSum": 0,
            "100WinRatio": 0,
            "overallWinRatio": 0,
            "stepNumber": 0
        }
        self.overallWinCount = 0                                                                # DEBUG - To store the overall win count for calculating overall win ratio
        self.overallLossCount = 0                                                               # DEBUG - To store the overall loss count for calculating overall win ratio
        self.action_history = [0 for i in range(5)]                                             # DEBUG - To store the history of actions taken for debugging and analysis
        
    def _relative_observation(self, obs):
        """
        Builds the policy observation from state errors and stored activation commands.

        Args:
            obs (np.ndarray): Physical state [angle in rad, velocity in rad/s].

        Returns:
            np.ndarray: Float32 array of shape (2 + nActiveTendons,): angle error,
                velocity error, then activations in the configured activeTendons order.
        """
        return np.concatenate((
            self.targetArray - np.asarray(obs[0:2]),
            self.allTendonActivations[self.activeTendonIDXs],
        )).astype(np.float32)

    def _physical_info(self):
        return {
            "angleRad": float(self.state[0]),
            "angularVelocityRadPerSec": float(self.state[1]),
            "targetAngleRad": float(self.target),
            "elapsedTimeSeconds": float(self.sim.data.time - self._episodeStartTime),
            "isWon": self._terminationReason == "success",
            "terminationReason": self._terminationReason,
        }

    def reset(self, initState = None, seed = None, options = None):
        if initState is None and options is not None:
            initState = options.get("initState")
        activation = float((options or {}).get("initialMuscleActivation", 0.0))
        if not np.isfinite(activation) or not 0 <= activation <= 1:
            raise ValueError("initialMuscleActivation must be between 0 and 1")
        if seed is not None:
            self.seed(seed)
        super().reset(seed=seed)
        rng = np.random.default_rng(seed=seed)

        if initState is not None:
            # Use a pre-defined starting point.
            # Physical state is [angle, velocity]; activations are reset separately.
            self.state = np.array(initState, dtype=float, copy=True)
            if self.state.shape != (2,) or not np.isfinite(self.state).all():
                raise ValueError("initState must contain a finite angle and velocity")
        else:
            # Reset to a random state
            # self.state = np.array([rng.uniform(0, self.envParams["thetaMax"]), rng.uniform(-self.envParams["omegaMax"], self.envParams["omegaMax"])], dtype=np.float32)

            # If arm is already ina suitable range, make a new random state
            self.state = np.array([rng.uniform(0, self.thetaMax), 0], dtype=np.float32)
            while self.__checkInRange(self.state[0], self.state[1]):
                self.state = np.array([rng.uniform(0, self.thetaMax), 0], dtype=np.float32)

        self.sim.data.qpos[:] = self.state[0] 
        self.sim.data.qvel[:] = self.state[1]
    
        # Restart the step number
        self._stepNum = 0
        self._stepsInRange = 0
        self._terminationReason = None
        self._episodeStartTime = float(self.sim.data.time)
        self._episode_reward = 0
        self.envSave = None

        # Restart muscle params
        self.bicepsActivation = activation
        self.tricepsActivation = activation
        self.allTendonActivations.fill(0)
        self.allTendonActivations[self.activeTendonIDXs] = activation
        self.sim.data.act[:] = self.allTendonActivations
        self.sim.data.ctrl[:] = self.allTendonActivations
        self.sim.forward()
        self.robot.sync_sims(self.sim, self.sim_obsd)
        self.robot._sensor_cache_refresh()

        # Start from the initial state's potential so no movement earns no shaping reward.
        self.prevShapingReward = self.__shapingReward()

        # DEBUG params
        self.accumulatedRewards = {
            "accumulatedDistanceReward": self.__distanceReward(self.target - self.state[0]) * self.weights["distance"],
            "accumulatedVelocityReward": self.__velocityReward(self.targetVelocity - self.state[1]) * self.weights["velocity"],
            "accumulatedShapingReward": 0,
            "accumulatedStep": 0,
            "accumulatedInRangeReward": 0,
            "accumulatedInRangeReward_theta": 0,
            "accumulatedInRangeReward_thetaDot": 0,
            "accumulatedTerminationReward_success": 0,
            "accumulatedTerminationReward_failure": 0,
            "accumulatedRelativeShapingReward": 0,
            "accumulatedTruncationReward": 0,
            "accumulatedRewardSum": 0
        }
        self.stepWiseParams = {
            "distanceReward": self.__distanceReward(self.target - self.state[0]) * self.weights["distance"],
            "velocityReward": self.__velocityReward(self.targetVelocity - self.state[1]) * self.weights["velocity"],
            "shapingReward": 0,
            "inRangeReward": 0,
            "inRangeReward_theta": 0,
            "inRangeReward_thetaDot": 0,
            "terminationReward_success": 0,
            "terminationReward_failure": 0,
            "relativeShapingReward": 0,
            "truncationReward": 0,
            "rewardSum": 0,
            "100WinRatio": 0,
            "overallWinRatio": 0,
            "stepNumber": 0
        }
        self.action_history = [0 for i in range(5)]  # DEBUG

        # DEBUG
        if 200 < len(self.episodeEndHistory): 
            self.episodeEndHistory.pop(0)
        
        return self._relative_observation(self.state), self._physical_info()

    def step(self, action):
        """
        Steps the environment with the given action.
        Having the necessary tendons, changes the action to be the activation 
        of the specified tendons, and then calls the super step function which 
        expects 6 actions.

        Args:
            action (int): 
                0 => Increase first tendon activation a single unit
                1 => Decrease first tendon activation a single unit
                2 => Increase second tendon activation a single unit
                3 => Decrease second tendon activation a single unit
                4 => Do nothing
        
        Returns: obs, reward, terminated, truncated, info
        
        The observation space of the inherited class is as follows:
        [elbowPosition, elbowVelocity, positionError, muscleActivations]
        
        The returned obs array is as follows:
        [distanceError, velocityError, activeTendonActivations...]
        """
        if self.initialized:
            if action == 0:
                self.allTendonActivations[self.activeTendonIDXs[0]] = self.allTendonActivations[self.activeTendonIDXs[0]] + self.activationStep
            elif action == 1:
                self.allTendonActivations[self.activeTendonIDXs[0]] = self.allTendonActivations[self.activeTendonIDXs[0]] - self.activationStep
            elif action == 2:
                self.allTendonActivations[self.activeTendonIDXs[1]] = self.allTendonActivations[self.activeTendonIDXs[1]] + self.activationStep
            elif action == 3:
                self.allTendonActivations[self.activeTendonIDXs[1]] = self.allTendonActivations[self.activeTendonIDXs[1]] - self.activationStep
            elif action == 4:
                pass # Do nothing
            
            np.clip(self.allTendonActivations, 0, 1, out=self.allTendonActivations)
            _action = self.allTendonActivations.copy()
            
            obs, reward, terminated, truncated, _ = super().step(_action)
            # Parent observations scale velocity by dt; rewards need current rad/s.
            self.state = np.array([self.sim.data.qpos[0], self.sim.data.qvel[0]])
            self._stepNum += 1
            
            reward, terminated, truncated, won, lstRewards = self.__calcRewards()
            
            info = {
                "distanceReward": lstRewards[0], 
                "velocityReward": lstRewards[1], 
                "inRangeReward": lstRewards[2], 
                "inRangeThetaReward": lstRewards[3], 
                "inRangeThetaDotReward": lstRewards[4], 
                "stepReward": lstRewards[5], 
                "shapingReward": lstRewards[6],
                "relativeShapingReward": lstRewards[7],
                "stepNum": self._stepNum,
                "bicepsForce":-1, # DEBUG - To be replaced with actual force values if needed
                "tricepsForce":-1, # DEBUG - To be replaced with actual force values if needed
                "bicepsTorque":-1, # DEBUG - To be replaced with actual force values if needed
                "tricepsTorque":-1, # DEBUG - To be replaced with actual force values if needed
                "torque":-1, # DEBUG - To be replaced with actual force values if needed
                "isWon": won
                } # DEBUG
            self.action_history[action] = self.action_history[action] + 1  # DEBUG
            info.update(self._physical_info())

            return self._relative_observation(self.state), reward, terminated, truncated, info
        else:
            return super().step(np.array([0, 0, 0, 0, 0, 0]))

    def __velocityReward(self, relativeThetaDot):
        """
        Args:
            relativeThetaDot (float): The relative thetaDot from target thetaDot 
        """
        err = relativeThetaDot # / self._omegaRange[0 if relativeThetaDot < self.targetVelocity else 1] # Normalize Omega
        return np.power(err,2)

    def __distanceReward(self, relativeTheta):
        """
        Args:
            relativeTheta (float): The relative theta from target theta 
        """
        err = relativeTheta # / self._thetaRange[0 if relativeTheta < self.target else 1] # Normalize theta
        return np.power(err,2)

    def __shapingReward(self):
        """
        Calculates the shaping reward of the current step. The higher 
        the reward, the more suitable the current state is. By default, 
        this number will be zero at best (When reached the target state)
        """
        # Both are negative numbers
        __distReward = self.__distanceReward(self.target - self.state[0]) * self.weights["distance"]
        __velReward = self.__velocityReward(self.targetVelocity - self.state[1]) * self.weights["velocity"]

        return __distReward + __velReward

    def __checkInRange(self, theta, thetaDot):
        """
        Checks to see weather the agent is in the suitable range
        """
        # Check numpy closeness as well to avoid rounding errors
        cond1 = (self.suitableThetaRange[0] <= theta <= self.suitableThetaRange[1]) or np.isclose(self.suitableThetaRange[0], theta) or np.isclose(self.suitableThetaRange[1], thetaDot)
        cond2 = (self.suitableOmegaRange[0] <= thetaDot <= self.suitableOmegaRange[1]) or np.isclose(self.suitableOmegaRange[0], thetaDot) or np.isclose(self.suitableOmegaRange[1], thetaDot)
        
        if(cond1 and cond2):
            return True
        return False

    def __calcRewards(self):
        # Calculate rewards
        __distReward = self.__distanceReward(self.target - self.state[0])
        __velReward = self.__velocityReward(self.targetVelocity - self.state[1])
        __stepReward = 1
        __inRangeReward = 0
        __inRangeThetaReward = 0
        __inRangeThetaDotReward = 0
        __successReward = 0
        __failureReward = 0
        __truncationReward = 0

        reward = 0
        terminated = False
        truncated = False
        won = False
        self._terminationReason = None

        # Suitability conditions
        cond1 = (self.suitableThetaRange[0] <= self.state[0] <= self.suitableThetaRange[1]) or np.isclose(self.suitableThetaRange[0], self.state[0]) or np.isclose(self.suitableThetaRange[1], self.state[0])
        cond2 = (self.suitableOmegaRange[0] <= self.state[1] <= self.suitableOmegaRange[1]) or np.isclose(self.suitableOmegaRange[0], self.state[1]) or np.isclose(self.suitableOmegaRange[1], self.state[1])

        if cond1:
            __inRangeThetaReward = 1

        if cond2:
            __inRangeThetaDotReward = 1

        if cond1 and cond2:
            self._stepsInRange += 1
            __inRangeReward = 1 # Add a small reward for being in suitable range in every step
            # print("IN RANGE")
            
            # Termination condition: Forearm position and velocity inside the range for 10 timesteps
            if self._stepsInRange >= self.targetStepsInRange:
                __successReward = 1
                terminated = True
                won = True
                print("REACHED SUCCESS")
        else:
            self._stepsInRange = 0

        # Termination condition: Forearm out of bounds
        if not (self.thetaMin < self.state[0] < self.thetaMax) or np.isclose(self.thetaMin, self.state[0]) or np.isclose(self.thetaMax, self.state[0]):
            __failureReward = -1
            __successReward = 0
            won = False
            terminated = True
            self._terminationReason = "joint_limit"
        elif won:
            self._terminationReason = "success"
        elif self.maxStepNumber <= self._stepNum:
            __failureReward = -1
            truncated = True
            self._terminationReason = "timeout"

        # DEBUG
        if __successReward == 1: 
            self.episodeEndHistory.append(True)
            self.overallWinCount += 1
        elif __failureReward == -1: 
            self.episodeEndHistory.append(False)
            self.overallLossCount += 1

        __distReward = self.weights["distance"] * __distReward
        __velReward = self.weights["velocity"] * __velReward
        __stepReward = self.weights["step"] * __stepReward
        __inRangeReward = self.weights["inRange"] * __inRangeReward
        __inRangeThetaReward = self.weights["inRangeTheta"] * __inRangeThetaReward
        __inRangeThetaDotReward = self.weights["inRangeThetaDot"] * __inRangeThetaDotReward
        __successReward = self.weights["termination_success"] * __successReward
        __failureReward = self.weights["termination_failure"] * __failureReward
        __truncationReward = self.weights["truncation"] * __truncationReward

        # Subtract the reward of previous step to avoid rewarding the same progress multiple times
        __relativeShapingReward = (self.__shapingReward() - self.prevShapingReward) * self.weights["shaping"]
        reward = __relativeShapingReward + __stepReward + __inRangeReward + __inRangeThetaReward + __inRangeThetaDotReward + __successReward + __failureReward + __truncationReward

        # Update the shaping reward
        self.prevShapingReward = self.__shapingReward()

        # DEBUG
        self.accumulatedRewards["accumulatedDistanceReward"] += __distReward # DEBUG
        self.accumulatedRewards["accumulatedVelocityReward"] += __velReward # DEBUG
        self.accumulatedRewards["accumulatedShapingReward"] += self.__shapingReward() # DEBUG
        self.accumulatedRewards["accumulatedStep"] += __stepReward # DEBUG
        self.accumulatedRewards["accumulatedInRangeReward"] += __inRangeReward # DEBUG
        self.accumulatedRewards["accumulatedInRangeReward_theta"] += __inRangeThetaReward # DEBUG
        self.accumulatedRewards["accumulatedInRangeReward_thetaDot"] += __inRangeThetaDotReward # DEBUG
        self.accumulatedRewards["accumulatedTerminationReward_success"] += __successReward # DEBUG
        self.accumulatedRewards["accumulatedTerminationReward_failure"] += __failureReward # DEBUG
        self.accumulatedRewards["accumulatedTruncationReward"] += __truncationReward # DEBUG
        self.accumulatedRewards["accumulatedRelativeShapingReward"] += __relativeShapingReward # DEBUG
        self.accumulatedRewards["accumulatedRewardSum"] += reward # DEBUG
        self.accumulatedRewards["stepNumber"] = self._stepNum # DEBUG

        # DEBUG
        self.stepWiseParams["distanceReward"] = __distReward # DEBUG
        self.stepWiseParams["velocityReward"] = __velReward # DEBUG
        self.stepWiseParams["shapingReward"] = self.__shapingReward() # DEBUG
        self.stepWiseParams["inRangeReward"] = __inRangeReward # DEBUG
        self.stepWiseParams["inRangeReward_theta"] = __inRangeThetaReward # DEBUG
        self.stepWiseParams["inRangeReward_thetaDot"] = __inRangeThetaDotReward # DEBUG
        self.stepWiseParams["terminationReward_success"] = __successReward # DEBUG
        self.stepWiseParams["terminationReward_failure"] = __failureReward # DEBUG
        self.stepWiseParams["relativeShapingReward"] = __relativeShapingReward # DEBUG
        self.stepWiseParams["truncationReward"] = __truncationReward # DEBUG
        self.stepWiseParams["rewardSum"] = reward # DEBUG
        self.stepWiseParams["100WinRatio"] = self.episodeEndHistory.count(True) / (self.episodeEndHistory.count(True) + self.episodeEndHistory.count(False) + 1e-6) * 100 # DEBUG
        self.stepWiseParams["overallWinRatio"] = self.overallWinCount / (self.overallWinCount + self.overallLossCount + 1e-6) * 100 # DEBUG
        self.stepWiseParams["stepNumber"] = self._stepNum
        
        if terminated or truncated:
            self.envSave = self.accumulatedRewards

        return reward, terminated, truncated, won, [__distReward, __velReward, __inRangeReward, __inRangeThetaReward, __inRangeThetaDotReward, __stepReward, self.__shapingReward(), __relativeShapingReward]
