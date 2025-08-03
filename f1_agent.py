'''
f1_agent.py
Reinforcement Learning Agent for F1 Strategy
This module implements a DQN agent for managing tire strategies
'''
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

class DQN(nn.Module):
    """Simple Deep Q-Network"""
    def __init__(self, state_size, action_size, hidden_size=64):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class F1StrategyAgent:
    """DQN Agent for F1 Strategy"""
    
    def __init__(self, state_size=5, action_size=4, lr=0.001, gamma=0.99, epsilon=1.0):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma  # Discount factor
        self.epsilon = epsilon  # Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = lr
        
        # Starting tire selection parameters
        self.tire_epsilon = 1.0  # Exploration rate for starting tire
        self.tire_epsilon_min = 0.1  # Keep some exploration
        self.tire_epsilon_decay = 0.995
        self.tire_q_values = np.zeros(3)  # Q-values for each starting compound
        self.tire_counts = np.zeros(3)  # Count of times each tire was used
        
        # Neural networks
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network = DQN(state_size, action_size).to(self.device)
        self.target_network = DQN(state_size, action_size).to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        
        # Experience replay
        self.memory = deque(maxlen=10000)
        self.batch_size = 32
        
        # Update target network every N steps
        self.update_target_every = 100
        self.steps = 0
        
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.append((state, action, reward, next_state, done))
        
    def act(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and random.random() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        self.q_network.eval()
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        self.q_network.train()
        
        return np.argmax(q_values.cpu().data.numpy())
    
    def replay(self):
        """Train the model on a batch of experiences"""
        if len(self.memory) < self.batch_size:
            return
            
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([e[0] for e in batch]).to(self.device)
        actions = torch.LongTensor([e[1] for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e[2] for e in batch]).to(self.device)
        next_states = torch.FloatTensor([e[3] for e in batch]).to(self.device)
        dones = torch.FloatTensor([e[4] for e in batch]).to(self.device)
        
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_network(next_states).max(1)[0].detach()
        target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))
        
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update target network
        self.steps += 1
        if self.steps % self.update_target_every == 0:
            self.update_target_network()
            
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def update_target_network(self):
        """Copy weights from main network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def choose_starting_tire(self, training=True):
        """Choose starting tire compound with exploration"""
        if training and random.random() <= self.tire_epsilon:
            # Explore: random choice
            return random.randrange(3)
        else:
            # Exploit: choose best tire based on experience
            # Add small noise to break ties
            q_values = self.tire_q_values + np.random.randn(3) * 0.01
            return np.argmax(q_values)
    
    def update_tire_knowledge(self, compound_idx, episode_reward):
        """Update knowledge about starting tire performance"""
        # Simple moving average of rewards for each starting compound
        self.tire_counts[compound_idx] += 1
        alpha = 1.0 / self.tire_counts[compound_idx]  # Learning rate
        self.tire_q_values[compound_idx] = (1 - alpha) * self.tire_q_values[compound_idx] + alpha * episode_reward
        
        # Decay exploration for tire selection
        if self.tire_epsilon > self.tire_epsilon_min:
            self.tire_epsilon *= self.tire_epsilon_decay
    
    def save(self, filepath):
        """Save the model"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'tire_q_values': self.tire_q_values,
            'tire_counts': self.tire_counts,
            'tire_epsilon': self.tire_epsilon
        }, filepath)
        
    def load(self, filepath):
        """Load the model"""
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps = checkpoint['steps']
        self.tire_q_values = checkpoint.get('tire_q_values', np.zeros(3))
        self.tire_counts = checkpoint.get('tire_counts', np.zeros(3))
        self.tire_epsilon = checkpoint.get('tire_epsilon', 0.1)
