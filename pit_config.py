"""
pit_config.py
Pit Stop Configuration for F1 Strategy
This module defines the pit stop time penalties for different circuits and scenarios.
It includes functions to retrieve pit stop times based on circuit and scenario.
"""
# Default pit stop time penalty (in seconds)
DEFAULT_PIT_TIME = 22.0
DEFAULT_SAFETY_CAR_PIT_TIME = 17.0

# Circuit-specific pit stop times (in seconds)
# These include the time lost in pit lane + actual stop time
CIRCUIT_PIT_TIMES = {
    "Silverstone": {"normal": 22.0, "safety_car": 18.0},
    "Monaco": {"normal": 21.0, "safety_car": 17.0},
    "Spa": {"normal": 16.0, "safety_car": 8.0},
    "Monza": {"normal": 24.0, "safety_car": 21.0},
    "Brazil": {"normal": 22.0, "safety_car": 15.0},
    "Austria": {"normal": 22.0, "safety_car": 15.0},
    "Hungary": {"normal": 21.0, "safety_car": 16.0},
    "Netherlands": {"normal": 19.0, "safety_car": 15.0},
    "Singapore": {"normal": 27.0, "safety_car": 24.0},
    "Japan": {"normal": 23.0, "safety_car": 17.0},
    "Abu Dhabi": {"normal": 20.0, "safety_car": 13.0},
    "Bahrain": {"normal": 23.0, "safety_car": 19.0},
    "Australia": {"normal": 19.0, "safety_car": 15.0},
    "Miami": {"normal": 22.0, "safety_car": 16.0},
    "Imola": {"normal": 24.0, "safety_car": 20.0},
    "Spain": {"normal": 25.0, "safety_car": 19.0},
    "Canada": {"normal": 18.0, "safety_car": 16.0},
    "Las Vegas": {"normal": 20.0, "safety_car": 15.0},
    "Mexico": {"normal": 22.0, "safety_car": 15.0},
    "Austin": {"normal": 20.0, "safety_car": 16.0},
    "Baku": {"normal": 20.0, "safety_car": 15.0},
    "Jeddah": {"normal": 19.0, "safety_car": 14.0},
}

def get_pit_time(circuit_name, scenario="normal"):
    """
    Get pit stop time penalty for a specific circuit and scenario
    
    Args:
        circuit_name: Name of the circuit
        scenario: "normal", "safety_car", or "slow_stop"
        
    Returns:
        float: Pit stop time penalty in seconds
    """
    circuit_times = CIRCUIT_PIT_TIMES.get(circuit_name, {})
    
    if scenario == "slow_stop":
        # Slow stop adds 30% to normal time
        normal_time = circuit_times.get("normal", DEFAULT_PIT_TIME)
        return normal_time * 1.3
    elif scenario == "safety_car":
        return circuit_times.get("safety_car", DEFAULT_SAFETY_CAR_PIT_TIME)
    else:  # normal
        return circuit_times.get("normal", DEFAULT_PIT_TIME)

# Pit stop scenarios
PIT_SCENARIOS = {
    "normal": {
        "description": "Normal pit stop"
    },
    "safety_car": {
        "description": "Pit stop under safety car"
    },
    "slow_stop": {
        "description": "Slow pit stop (wheel gun issue, etc.)"
    }
}