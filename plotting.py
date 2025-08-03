'''plotting.py
Utility functions for plotting training progress of the F1 strategy agent.
This module provides functions to visualize the agent's performance over training episodes,
including total rewards, race times, and rule violations.
'''
import numpy as np
import matplotlib.pyplot as plt

def plot_training_progress(rewards, times, violations, circuit_name):
    """Plot training metrics"""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
    
    # Smooth data for plotting
    window = 20
    smoothed_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
    smoothed_times = np.convolve(times, np.ones(window)/window, mode='valid')
    
    # Plot rewards
    ax1.plot(rewards, alpha=0.3, color='blue')
    ax1.plot(range(window-1, len(rewards)), smoothed_rewards, color='blue', linewidth=2)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title(f'{circuit_name} - Training Rewards')
    ax1.grid(True)
    
    # Plot race times
    ax2.plot(times, alpha=0.3, color='green')
    ax2.plot(range(window-1, len(times)), smoothed_times, color='green', linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Race Time (seconds)')
    ax2.set_title(f'{circuit_name} - Race Times')
    ax2.grid(True)
    
    # Plot violations
    violation_rate = []
    for i in range(0, len(violations), 10):
        rate = sum(violations[i:i+10]) / min(10, len(violations)-i)
        violation_rate.extend([rate] * min(10, len(violations)-i))
    
    ax3.plot(violation_rate, color='red', linewidth=2)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Rule Violation Rate')
    ax3.set_title(f'{circuit_name} - Two-Compound Rule Violations')
    ax3.set_ylim(-0.1, 1.1)
    ax3.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'plots/training_progress_{circuit_name.lower().replace(" ", "_")}.png')
    plt.show()