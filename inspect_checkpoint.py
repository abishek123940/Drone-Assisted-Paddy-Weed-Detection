
import torch
from pathlib import Path

checkpoint_path = Path("models/best_convnext_model.pth")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

print("CHECKPOINT INFORMATION")
print("=" * 40)

print("Checkpoint keys:", checkpoint.keys())

print("Epoch:", checkpoint.get("epoch"))
print("Best Dice:", checkpoint.get("best_dice"))

state = checkpoint["model_state_dict"]

print("\nTotal parameter entries:", len(state))

print("\nFirst 15 parameter names:")
for key in list(state.keys())[:15]:
    print(key, state[key].shape)

print("\nFinal 10 parameter names:")
for key in list(state.keys())[-10:]:
    print(key, state[key].shape)
