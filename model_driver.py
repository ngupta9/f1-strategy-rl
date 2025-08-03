'''
model_driver.py
Main driver script for the F1 strategy reinforcement learning agent.
This script initializes the environment and agent, preprocesses data, and runs training episodes.
'''
import os
import fastf1
import warnings
warnings.filterwarnings('ignore')

from tire_model import F1TireModel
from data_collection import collect_data, preprocess_data

def setup_directories():
    """Create necessary directories"""
    # Create models directories
    if not os.path.exists('tire_models'):
        os.makedirs('tire_models')
    if not os.path.exists('rl_models'):
        os.makedirs('rl_models')
    
    # Create cache directory for Fast-F1
    if not os.path.exists('cache'):
        os.makedirs('cache')
    
    fastf1.Cache.enable_cache('cache')

def main_pipeline(circuit, years):
    """
    Main pipeline: load existing model or train new one
    """
    setup_directories()
    
    # Generate model filename
    model_filename = f"{circuit.lower().replace(' ', '_')}_tire_model.pkl"
    model_path = os.path.join('tire_models', model_filename)
    
    # Check if model already exists
    if os.path.exists(model_path):
        print(f"Loading existing model for {circuit}...")
        model = F1TireModel()
        model.load_model(model_path)
        print(f"✅ Model loaded from {model_path}")
        return model, None
    
    # Train new model
    print(f"Training new model for {circuit}...")
    model = F1TireModel()
    
    # Collect and preprocess data
    df = collect_data(years, circuit)
    if len(df) == 0:
        print("❌ No data collected")
        return None
    
    X, y, processed_df = preprocess_data(df)
    
    # Train model
    model.train_model(X, y)
    
    # Save model
    model.save_model(model_path)
    print(f"✅ Model saved to {model_path}")
    
    return model, processed_df

if __name__ == "__main__":
    # Example usage
    circuit = "Silverstone"
    years = [2022, 2023]
    
    model, processed_df = main_pipeline(circuit, years)
    
    if model:
        # Test prediction
        compound = "MEDIUM"  # Example compound
        tire_age = 20  # in laps        
        
        # Calculate mid-range temperature from actual data
        if processed_df is not None:
            temp_min = processed_df['track_temp'].min()
            temp_max = processed_df['track_temp'].max()
            mid_temp = int((temp_min + temp_max) / 2)
        else:
            # Default temperature when loading existing model
            mid_temp = 30
            
        fuel_load = 50  # percentage
        car_tier = 1  # midfield
        print(f"\nPredicting lap time for {circuit} with {compound} tires, age {tire_age} laps, "
              f"mid temp {mid_temp}°C, fuel load {fuel_load}%, car tier {car_tier}...")
        lap_time = model.predict_lap_time(compound, tire_age, mid_temp, fuel_load, car_tier)
        print(f"Test prediction: {lap_time:.3f}s")