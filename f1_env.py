'''
f1_env.py
F1 Strategy Environment for Reinforcement Learning
This module implements the F1 strategy environment using OpenAI Gymnasium.
It simulates the F1 racing experience, including tire management, fuel consumption, and race strategy.
'''
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from tire_model import F1TireModel
from data_collection import get_circuit_info
from pit_config import get_pit_time
import os

class F1StrategyEnv(gym.Env):
    """F1 Strategy Environment for RL"""
    
    def __init__(self, circuit_name, model_path=None, track_temp=30, car_tier=1):
        super(F1StrategyEnv, self).__init__()
        
        # Circuit info
        self.circuit_name = circuit_name
        self.race_laps, self.fuel_per_lap = get_circuit_info(circuit_name)
        self.starting_fuel = 110  # kg
        
        # Constants
        self.track_temp = track_temp
        self.car_tier = car_tier
        self.pit_time_penalty = get_pit_time(circuit_name)  # Circuit-specific pit time
        
        # Tire compounds
        self.compounds = ['SOFT', 'MEDIUM', 'HARD']
        self.compound_to_idx = {c: i for i, c in enumerate(self.compounds)}
        
        # Load tire model
        self.tire_model = F1TireModel()
        if model_path and os.path.exists(model_path):
            self.tire_model.load_model(model_path)
        else:
            # Try to load from default location
            default_path = f"tire_models/{circuit_name.lower().replace(' ', '_')}_tire_model.pkl"
            if os.path.exists(default_path):
                self.tire_model.load_model(default_path)
            else:
                raise ValueError(f"No model found for circuit {circuit_name}")
        
        # Action space: pit (0=no, 1=yes) + if pit, which compound (0=soft, 1=medium, 2=hard)
        # We'll use a single discrete action space: 0=no pit, 1=pit to soft, 2=pit to medium, 3=pit to hard
        self.action_space = spaces.Discrete(4)
        
        # State space: [compound_idx, tire_age, fuel_load%, remaining_laps, on_pit_lap]
        # We'll normalize these for the neural network
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0]),
            high=np.array([2, 50, 100, self.race_laps, 1]),
            dtype=np.float32
        )
        
        # Episode tracking
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Starting conditions
        self.remaining_laps = self.race_laps
        self.cumulative_time = 0.0
        self.on_pit_lap = False
        
        # Starting compound can be specified or random
        if options and 'starting_compound' in options:
            # Ensure starting_compound is a Python int
            self.current_compound_idx = int(options['starting_compound'])
        else:
            # Default to random if not specified
            self.current_compound_idx = int(self.np_random.integers(0, 3))
        
        self.tire_age = 0
        
        # Fuel load (starts at 100%)
        self.fuel_load = 100.0
        
        # Track compounds used (for two-compound rule)
        # IMPORTANT: Create a fresh set each time to avoid accumulation
        self.compounds_used = set()
        self.compounds_used.add(int(self.current_compound_idx))
        
        # Get initial state
        state = self._get_state()
        return state, {}
    
    def _get_state(self):
        """Get current state as numpy array"""
        return np.array([
            self.current_compound_idx,
            self.tire_age,
            self.fuel_load,
            self.remaining_laps,
            float(self.on_pit_lap)
        ], dtype=np.float32)
    
    def _calculate_lap_time(self):
        """Calculate lap time using the tire model"""
        lap_time = self.tire_model.predict_lap_time(
            compound=self.compounds[self.current_compound_idx],
            tire_age=self.tire_age,
            track_temp=self.track_temp,
            fuel_load=self.fuel_load,
            car_tier=self.car_tier
        )
        
        # Add pit time penalty if on pit lap
        if self.on_pit_lap:
            lap_time += self.pit_time_penalty
            
        return lap_time
    
    def step(self, action):
        """Execute one time step within the environment"""
        # Parse action
        pit_decision = action > 0
        new_compound_idx = int(action - 1) if pit_decision else self.current_compound_idx
        
        # Reset pit lap flag
        self.on_pit_lap = False
        
        # Track if we actually pitted this lap (for detection)
        pitted_this_lap = False

        # Handle pit stop; don't allow pitting on fresh tyres and on last few laps
        if pit_decision and self.tire_age > 5 and self.remaining_laps > 5:
            self.on_pit_lap = True
            self.current_compound_idx = new_compound_idx
            # Ensure we add Python int, not numpy int
            self.compounds_used.add(int(self.current_compound_idx))
            self.tire_age = 0  # Fresh tires
            pitted_this_lap = True
        
        # Calculate lap time
        lap_time = self._calculate_lap_time()
        self.cumulative_time += lap_time
        
        # Update state
        self.remaining_laps -= 1
        
        # Update tire age ONLY if we didn't pit
        # (if we pitted, tire_age stays at 0 for fresh tires)
        if not pitted_this_lap:
            self.tire_age += 1
        
        # Update fuel (linear consumption)
        fuel_used_kg = self.fuel_per_lap
        fuel_used_pct = (fuel_used_kg / self.starting_fuel) * 100
        self.fuel_load = max(0, self.fuel_load - fuel_used_pct)
        
        # Check if episode is done
        done = self.remaining_laps <= 0
        
        # Calculate reward
        reward = self._calculate_reward(done, lap_time)
        
        # Get new state
        state = self._get_state()
        
        # Additional info
        info = {
            'lap_time': lap_time,
            'cumulative_time': self.cumulative_time,
            'compounds_used': [self.compounds[idx] for idx in self.compounds_used],
            'current_compound': self.compounds[self.current_compound_idx],
            'tire_age': self.tire_age,
            'pitted_this_lap': pitted_this_lap  # Add this for debugging
        }
        
        return state, reward, done, False, info
    
    def _calculate_reward(self, done, lap_time):
        """Calculate reward based on objectives"""
        if done:
            # On the final lap, only apply the rule violation penalty
            # The lap time penalty has already been applied for all laps
            if len(self.compounds_used) < 2:
                # Penalty for violating two-compound rule
                # This is in ADDITION to the lap time penalties already received
                return -5000
            else:
                # No additional penalty - the race time is already penalized through lap rewards
                return 0
        else:
            # During the race, penalty is the negative lap time
            if self.on_pit_lap:
                    return -lap_time - 30  # Extra penalty for pitting
            else:
                return -lap_time
    
    def render(self, mode='human'):
        """Render the environment state"""
        # Convert cumulative time to MM:SS.mmm format
        minutes = int(self.cumulative_time // 60)
        seconds = self.cumulative_time % 60
        time_str = f"{minutes}:{seconds:06.3f}"
        
        print(f"Lap {self.race_laps - self.remaining_laps + 1}/{self.race_laps} | "
              f"Compound: {self.compounds[self.current_compound_idx]} (age: {self.tire_age}) | "
              f"Fuel: {self.fuel_load:.1f}% | "
              f"Time: {time_str}")
