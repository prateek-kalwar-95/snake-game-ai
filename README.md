# Snake AI - Reinforcement Learning with PyTorch

An intelligent Snake game agent trained using **Deep Q-Learning (DQL)** to achieve superior gameplay performance. This project demonstrates reinforcement learning concepts by building an AI that learns to play the classic Snake game.

## Features

- 🤖 **AI Agent**: Deep Q-Learning neural network agent
- 🎮 **Snake Game**: Fully functional Pygame-based game environment
- 📊 **Training Visualization**: Real-time plotting of training progress and scores
- 💾 **Model Persistence**: Save and load trained models
- 📈 **Training State Management**: Resume training from checkpoint
- 🧠 **Neural Network**: 2-layer feedforward network with 256 hidden units

## Project Structure

```
snake-ai/
├── agent.py              # RL agent with Deep Q-Learning logic
├── game.py               # Snake game environment (Pygame)
├── model.py              # Neural network architecture and trainer
├── helper.py             # Visualization and utility functions
├── visualize_weights.py   # Visualize trained model weights
├── model/                # Trained model weights
│   └── model.pth        # PyTorch model checkpoint
├── training_state/       # Training metadata
│   └── training_state.json
└── README.md            # This file
```

## Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. **Clone the repository** (or navigate to the project directory):
```bash
cd snake-ai
```

2. **Create a virtual environment** (optional but recommended):
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

3. **Install PyTorch**:

PyTorch installation varies based on your system (CPU/GPU, OS, CUDA version). Get your custom installation command from the official PyTorch website:

👉 **[https://pytorch.org/](https://pytorch.org/)**

Visit the link above and select:
- Your operating system (Windows, macOS, Linux)
- Package manager (pip, conda, etc.)
- Python version
- CUDA version (if using GPU) or just CPU

This will generate a custom command like:
```bash
# Example for CPU
pip install torch torchvision torchaudio

# Example for GPU with CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Copy and run the generated command in your terminal.

4. **Install remaining dependencies**:
```bash
pip install pygame numpy matplotlib
```

Or install all at once:
```bash
pip install -r requirements.txt
```

## Usage

### Train the Agent

Start training the AI agent:
```bash
python agent.py
```

The agent will:
- Play multiple games in headless mode
- Learn from each game
- Track high scores and training progress
- Save the model periodically
- Display training metrics and visualization

### Visualize Training Progress

View weight distributions and training statistics:
```bash
python visualize_weights.py
```

## How It Works

### Deep Q-Learning Algorithm

The agent uses Deep Q-Learning, a model-free reinforcement learning algorithm that:

1. **Observes State**: 11 features representing:
   - Directions with obstacles
   - Current movement direction
   - Food location relative to snake head

2. **Predicts Actions**: Neural network outputs Q-values for 3 possible moves:
   - Turn left
   - Continue straight
   - Turn right

3. **Takes Action & Collects Reward**:
   - +10 for eating food
   - 0 for continuing
   - -10 for hitting walls/self

4. **Learns**: Updates network weights using Mean Squared Error loss

### Key Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Memory Size | 100,000 | Experience replay buffer |
| Batch Size | 1,000 | Samples per training step |
| Learning Rate | 0.001 | Optimizer step size |
| Gamma (γ) | 0.9 | Discount factor |
| Epsilon (ε) | Decaying | Exploration vs exploitation |

## Model Performance

The trained model improves over time:
- **Early Games**: Random exploration (scores: 2-5)
- **Mid Training**: Learning patterns (scores: 10-30)
- **Late Training**: Strong strategy (scores: 50+)

## Dependencies

See `requirements.txt` for exact versions. Main libraries:
- **PyTorch**: Deep learning framework
- **Pygame**: Game rendering
- **NumPy**: Numerical computations
- **Matplotlib**: Training visualization

## Learning Resources

This project is inspired by and follows Deep Q-Learning principles from:
- [Deep Q-Network (DQN) Paper](https://arxiv.org/abs/1312.5602)
- Reinforcement Learning fundamentals


