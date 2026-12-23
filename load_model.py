import torch
from convnext_model import ConvNeXtSegmentation

# Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

# Load checkpoint
checkpoint = torch.load(
    "models/best_convnext_model.pth",
    map_location="cpu",
    weights_only=False
)

# Create model
model = ConvNeXtSegmentation(pretrained=False)

# Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])

# Move model to device
model = model.to(device)

# Evaluation mode
model.eval()

print("\nConvNeXt model loaded successfully!")
print("Training epoch:", checkpoint["epoch"])
print("Best validation Dice:", checkpoint["best_dice"])
print("Model device:", next(model.parameters()).device)