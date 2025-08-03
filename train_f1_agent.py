'''
train_f1_agent.py
Main training and evaluation script for the F1 strategy reinforcement learning agent.
This module handles the training loop, agent evaluation, and plotting of training progress.
'''

import numpy as np
from f1_env import F1StrategyEnv
from f1_agent import F1StrategyAgent
from plotting import plot_training_progress
import os

def train_agent(circuit_name, num_episodes=500, track_temp=30, car_tier=1):
    """Train the F1 strategy agent"""
    
    # Create environment
    env = F1StrategyEnv(circuit_name, track_temp=track_temp, car_tier=car_tier)
    
    # Create agent
    agent = F1StrategyAgent(state_size=5, action_size=4)
    
    # Training metrics
    episode_rewards = []
    episode_times = []
    episode_violations = []  # Track rule violations
    
    print(f"Training F1 Strategy Agent for {circuit_name}")
    print(f"Race distance: {env.race_laps} laps")
    print("-" * 50)
    
    for episode in range(num_episodes):
        # Choose starting tire using agent's strategy
        starting_compound = agent.choose_starting_tire(training=True)
        
        # Reset environment with chosen starting tire (ensure it's a Python int)
        state, _ = env.reset(options={'starting_compound': int(starting_compound)})
        total_reward = 0
        done = False
        
        # Track pit stops for strategy display
        pit_stops = []
        tire_stints = [(env.compounds[starting_compound], 1)]  # (compound, start_lap)
        
        while not done:
            # Choose action
            action = int(agent.act(state, training=True))
            
            # Store current state before action
            current_lap = env.race_laps - env.remaining_laps + 1
            
            # Take action
            next_state, reward, done, _, info = env.step(action)
            
            # Track pit stops using the new info field
            if info.get('pitted_this_lap', False):
                pit_stops.append(current_lap)
                
                # Finalize the previous stint
                if len(tire_stints) > 0 and len(tire_stints[-1]) == 2:
                    tire_stints[-1] = (tire_stints[-1][0], tire_stints[-1][1], current_lap)
                # Start new stint with actual compound
                tire_stints.append((env.compounds[env.current_compound_idx], current_lap + 1))
            
            # Store experience
            agent.remember(state, action, reward, next_state, done)
            
            # Update state
            state = next_state
            total_reward += reward
            
            # Train agent
            if len(agent.memory) > agent.batch_size:
                agent.replay()
        
        # Track metrics
        episode_rewards.append(total_reward)
        episode_times.append(info['cumulative_time'])
        
        # Check for rule violations
        violated = len(info['compounds_used']) < 2
        episode_violations.append(violated)
        
        # Update agent's tire selection knowledge
        agent.update_tire_knowledge(starting_compound, total_reward)
        
        # Print progress
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            avg_time = np.mean(episode_times[-10:])
            violations = sum(episode_violations[-10:])
            
            # Convert average time to MM:SS format
            avg_minutes = int(avg_time // 60)
            avg_seconds = avg_time % 60
            avg_time_str = f"{avg_minutes}:{avg_seconds:05.2f}"
            
            print(f"Episode {episode + 1}/{num_episodes} | "
                  f"Avg Reward: {avg_reward:.2f} | "
                  f"Avg Time: {avg_time_str} | "
                  f"Violations: {violations}/10 | "
                  f"Epsilon: {agent.epsilon:.3f}")
            
            # Show last race strategy
            if (episode + 1) % 50 == 0:
                # Convert time to MM:SS.mmm format
                race_time = info['cumulative_time']
                minutes = int(race_time // 60)
                seconds = race_time % 60
                time_str = f"{minutes}:{seconds:06.3f}"
                
                # Finalize last stint
                if len(tire_stints) > 0 and len(tire_stints[-1]) == 2:
                    tire_stints[-1] = (tire_stints[-1][0], tire_stints[-1][1], env.race_laps)
                
                # Format strategy
                strategy_str = ""
                num_stops = len(tire_stints) - 1  # Number of pit stops
                for i, stint in enumerate(tire_stints):
                    # Check if stint has been finalized with end lap (length 3) or is still ongoing (length 2)
                    if len(stint) == 3:
                        compound, start_lap, end_lap = stint
                        strategy_str += f"{compound[0]}({start_lap}-{end_lap}) "
                    else:
                        compound, start_lap = stint
                        strategy_str += f"{compound[0]}({start_lap}-{env.race_laps}) "
                strategy_str = " -> ".join(strategy_str.split())
                print(f"  Last race: {time_str}, Strategy: {num_stops}-stop, {strategy_str.strip()}")
    
    # Save the trained agent
    agent_path = f"rl_models/{circuit_name.lower().replace(' ', '_')}_strategy_agent.pth"
    agent.save(agent_path)
    print(f"\nAgent saved to {agent_path}")
    
    # Plot training progress
    plot_training_progress(episode_rewards, episode_times, episode_violations, circuit_name)
    
    return env, agent

def evaluate_agent(circuit_name, track_temp=30, car_tier=1):
    """Evaluate a trained agent using one episode per starting tire (Soft, Medium, Hard)"""
    
    # Load environment and agent
    env = F1StrategyEnv(circuit_name, track_temp=track_temp, car_tier=car_tier)
    agent = F1StrategyAgent(state_size=5, action_size=4)
    
    # Load trained model
    agent_path = f"rl_models/{circuit_name.lower().replace(' ', '_')}_strategy_agent.pth"
    if os.path.exists(agent_path):
        agent.load(agent_path)
        print(f"Loaded agent from {agent_path}")
    else:
        print("No trained agent found. Please train first.")
        return
    
    print(f"\nEvaluating agent on {circuit_name} (1 episode per starting tire)")
    print("-" * 60)
    
    strategies = []
    
    for idx, starting_compound in enumerate(range(3)):  # 0: Soft, 1: Medium, 2: Hard
        state, _ = env.reset(options={'starting_compound': int(starting_compound)})
        done = False
        
        tire_stints = [(env.compounds[starting_compound], 1)]
        
        while not done:
            action = int(agent.act(state, training=False))
            current_lap = env.race_laps - env.remaining_laps + 1
            next_state, reward, done, _, info = env.step(action)
            
            if info.get('pitted_this_lap', False):
                if len(tire_stints) > 0 and len(tire_stints[-1]) == 2:
                    tire_stints[-1] = (tire_stints[-1][0], tire_stints[-1][1], current_lap)
                tire_stints.append((env.compounds[env.current_compound_idx], current_lap + 1))
            
            state = next_state
        
        # Finalize last stint
        if len(tire_stints) > 0 and len(tire_stints[-1]) == 2:
            tire_stints[-1] = (tire_stints[-1][0], tire_stints[-1][1], env.race_laps)
        
        # Build strategy string with arrows
        stint_parts = []
        for stint in tire_stints:
            if len(stint) == 3:
                compound, start_lap, end_lap = stint
            else:
                compound, start_lap = stint
                end_lap = env.race_laps
            stint_parts.append(f"{compound[0]}({start_lap}-{end_lap})")
        strategy_str = " -> ".join(stint_parts)
        
        strategies.append({
            'time': info['cumulative_time'],
            'compounds': info['compounds_used'],
            'stints': tire_stints,
            'strategy_str': strategy_str,
            'num_stops': len(tire_stints) - 1,
            'valid': len(info['compounds_used']) >= 2,
            'starting_compound': env.compounds[starting_compound],
            'plan': f"Plan {chr(65 + idx)}"
        })
        
        minutes = int(info['cumulative_time'] // 60)
        seconds = info['cumulative_time'] % 60
        time_str = f"{minutes}:{seconds:06.3f}"
        
        print(f"{strategies[-1]['plan']}: Start on {env.compounds[starting_compound]} | {time_str} | "
              f"Strategy: {strategies[-1]['num_stops']}-stop, {strategy_str} | "
              f"Valid: {'✓' if strategies[-1]['valid'] else '✗'}")
    
    # Summary
    valid_races = [s for s in strategies if s['valid']]
    if valid_races:       
        # Best strategy
        best_strategy = min(valid_races, key=lambda s: s['time'])
        best_minutes = int(best_strategy['time'] // 60)
        best_seconds = best_strategy['time'] % 60
        best_time_str = f"{best_minutes}:{best_seconds:05.2f}"
        
        print(f"\n🏁 Best Strategy: {best_strategy['plan']} >> {best_strategy['strategy_str']}")
        print(f"    Time: {best_time_str}")
    else:
        print("\nNo valid races completed!")