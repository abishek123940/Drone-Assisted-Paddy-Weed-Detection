import torch
import os

MODEL_PATH = "models/best_convnext_model.pth"

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

print("CHECKPOINT DETAILS")
print("=" * 40)
print("Checkpoint exists:", os.path.exists(MODEL_PATH))
print("Keys:", checkpoint.keys())
print("Epoch:", checkpoint.get("epoch"))
print("Best validation Dice:", checkpoint.get("best_dice"))
print("Model parameters:", len(checkpoint["model_state_dict"]))