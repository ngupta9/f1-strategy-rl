"""
rl_driver.py
Reinforcement Learning Driver for F1 Strategy
This script serves as the main entry point for training and evaluating the F1 strategy agent.
It initializes the environment and agent, runs training episodes, and evaluates the agent's performance.
"""
from train_f1_agent import train_agent, evaluate_agent
import warnings
warnings.filterwarnings('ignore')

def main():
    # Choose circuit
    circuit = "Silverstone"  # Can be any circuit in get_circuit_info()
    
    # Set race conditions
    track_temp = 30  # degrees Celsius
    car_tier = 1     # 0=top team, 1=midfield, 2=backmarker
    num_training_episodes = 2000  # Number of training episodes
    only_evaluate = True  # Set to True to skip training and only evaluate existing agent

    print("=" * 60)
    print(f"F1 STRATEGY RL AGENT - {circuit.upper()}")
    print("=" * 60)
    
    # Option 1: Training
    if not only_evaluate:
        print(f"\nStarting training ({num_training_episodes} episodes)...")
        env, agent = train_agent(
            circuit_name=circuit,
            num_episodes=num_training_episodes,
            track_temp=track_temp,
        car_tier=car_tier
    )
    
    # Option 2: Load and evaluate existing agent
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)

    evaluate_agent(
        circuit_name=circuit,
        track_temp=track_temp,
        car_tier=car_tier
    )

if __name__ == "__main__":
    main()