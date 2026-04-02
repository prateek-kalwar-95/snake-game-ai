import torch
from model import Linear_QNet
import numpy as np

# Create the model with the same architecture
model = Linear_QNet(11, 256, 3)

# Load the saved weights
model_file = './model/model.pth'
try:
    model.load_state_dict(torch.load(model_file))
    print(f"Successfully loaded model from {model_file}\n")
except FileNotFoundError:
    print(f"Model file not found at {model_file}")
    exit()

# Get the hidden layer weights (linear1)
hidden_weights = model.linear1.weight
hidden_bias = model.linear1.bias

# Get the output layer weights (linear2)
output_weights = model.linear2.weight
output_bias = model.linear2.bias

print("=" * 80)
print("HIDDEN LAYER (linear1) - Input to Hidden")
print("=" * 80)
print(f"Shape: {hidden_weights.shape} (256 neurons × 11 inputs)")
print(f"Weights:\n{hidden_weights}\n")
print(f"Bias shape: {hidden_bias.shape}")
print(f"Bias values:\n{hidden_bias}\n")

print("=" * 80)
print("OUTPUT LAYER (linear2) - Hidden to Output")
print("=" * 80)
print(f"Shape: {output_weights.shape} (3 outputs × 256 hidden neurons)")
print(f"Weights:\n{output_weights}\n")
print(f"Bias shape: {output_bias.shape}")
print(f"Bias values:\n{output_bias}\n")

print("=" * 80)
print("WEIGHT STATISTICS")
print("=" * 80)
print(f"Hidden Layer Weights - Min: {hidden_weights.min():.6f}, Max: {hidden_weights.max():.6f}, Mean: {hidden_weights.mean():.6f}, Std: {hidden_weights.std():.6f}")
print(f"Hidden Layer Bias - Min: {hidden_bias.min():.6f}, Max: {hidden_bias.max():.6f}, Mean: {hidden_bias.mean():.6f}, Std: {hidden_bias.std():.6f}")
print(f"Output Layer Weights - Min: {output_weights.min():.6f}, Max: {output_weights.max():.6f}, Mean: {output_weights.mean():.6f}, Std: {output_weights.std():.6f}")
print(f"Output Layer Bias - Min: {output_bias.min():.6f}, Max: {output_bias.max():.6f}, Mean: {output_bias.mean():.6f}, Std: {output_bias.std():.6f}")
