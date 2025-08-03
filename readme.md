# F1 Strategy Reinforcement Learning 🏎️

An AI-powered Formula 1 race strategy optimizer using Deep Q-Learning (DQN) and real F1 telemetry data. This system learns optimal tire strategies by training on historical race data and simulating thousands of race scenarios.

![Strategy Visualization](plots/silverstone-strategy-display.png)

## 🎯 Features

- **Real F1 Data Integration**: Collects and processes actual F1 race data using the Fast-F1 API
- **Tire Degradation Modeling**: XGBoost-based model that predicts lap times based on tire compound, age, track conditions, and fuel load
- **Deep Reinforcement Learning**: DQN agent that learns optimal pit stop strategies
- **Circuit-Specific Optimization**: Customized strategies for different F1 circuits

## 📊 Example Results

```
============================================================
EVALUATION
============================================================
Evaluating agent on Silverstone (1 episode per starting tire)
------------------------------------------------------------
Plan A: Start on SOFT | 81:21.570 | Strategy: 2-stop, S(1-7) -> H(8-30) -> H(31-52) | Valid: ✓
Plan B: Start on MEDIUM | 81:22.704 | Strategy: 2-stop, M(1-23) -> H(24-42) -> H(43-52) | Valid: ✓
Plan C: Start on HARD | 81:23.939 | Strategy: 2-stop, H(1-26) -> H(27-45) -> H(46-52) | Valid: ✗
🏁 Best Strategy: Plan A >> S(1-7) -> H(8-30) -> H(31-52)
    Time: 81:21.57
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- CUDA-capable GPU (optional, for faster training)

### Installation

1. Create conda environment:
```bash
conda env create -f environment.yml
conda activate f1-rl
```

### Basic Usage

1. **Train tire degradation model** (uses real F1 data):
```python
python model_driver.py
```

2. **Train AND Evaluate RL strategy agent**:
```python
# In rl_driver.py, set:
only_evaluate = False
# Then run:
python rl_driver.py
```

## 📁 Project Structure

```
f1-strategy-rl/
├── data_collection.py    # F1 data collection and preprocessing
├── tire_model.py         # XGBoost tire degradation model
├── f1_env.py             # OpenAI Gym environment for F1 racing
├── f1_agent.py           # DQN reinforcement learning agent
├── train_f1_agent.py     # Training and evaluation functions
├── model_driver.py       # Tire model training pipeline
├── rl_driver.py          # Main RL training/evaluation script
├── plotting.py           # Training visualization utilities
├── pit_config.py         # Circuit-specific pit stop timings
├── environment.yml       # Conda environment specification
```

## 🏁 How It Works

### 1. Data Collection
The system collects real F1 telemetry data using the Fast-F1 API:
- Lap times for different tire compounds
- Track temperatures and conditions
- Fuel loads throughout races
- Car performance tiers (top teams, midfield, backmarkers)

### 2. Tire Degradation Model
An XGBoost model predicts lap times based on:
- **Tire compound** (Soft, Medium, Hard)
- **Tire age** (laps on current tires)
- **Track temperature**
- **Fuel load** (decreases throughout race)
- **Car tier** (performance level)

### 3. RL Environment
A custom OpenAI Gym environment simulates F1 races:
- **State**: [compound_idx, tire_age, fuel_load%, remaining_laps, on_pit_lap]
- **Actions**: Continue (0), Pit for Soft (1), Pit for Medium (2), Pit for Hard (3)
- **Rewards**: Negative lap time (minimize total race time)
- **Constraints**: Must use at least 2 different tire compounds (F1 rules)

### 4. DQN Agent
The Deep Q-Network learns optimal strategies by:
- Exploring different pit stop timings
- Learning tire compound selections
- Balancing tire degradation vs. pit stop time loss
- Adapting to different starting tire choices

## 🔧 Configuration

### Supported Circuits
- Silverstone
- Monaco
- Spa
- Monza
- Brazil (Interlagos)
- Austria
- Hungary
- Netherlands
- Singapore
- Japan (Suzuka)
- Abu Dhabi
- Bahrain
- Australia

### Training Parameters
In `rl_driver.py`:
```python
circuit = "Silverstone"         # Choose circuit
track_temp = 30                 # Track temperature (°C)
car_tier = 1                    # 0=Top, 1=Midfield, 2=Backmarker
num_training_episodes = 2000    # Training episodes
```

### Model Hyperparameters
- **DQN Architecture**: 3-layer fully connected (64 hidden units)
- **Learning Rate**: 0.001
- **Discount Factor (γ)**: 0.99
- **Epsilon Decay**: 0.995
- **Replay Buffer**: 10,000 experiences
- **Batch Size**: 32

## 📈 Training Progress

The system tracks three key metrics during training:
1. **Total Reward**: Negative total race time (higher is better)
2. **Race Time**: Actual race completion time
3. **Rule Violations**: Races that didn't use 2+ compounds

![Training Progress](plots/training_progress_silverstone.png)

## Author

**Nikhil Gupta**

---
*Deep reinforcement learning meets Formula 1: Where tire physics and optimal strategy converge through data-driven simulation.*