
import torch
from unet_model import UNet

model = UNet()

checkpoint = torch.load(
    "models/best_unet_model.pth",
    map_location="cpu",
    weights_only=True
)

result = model.load_state_dict(checkpoint)

print("U-Net loaded successfully!")
print(result)

model.eval()

with torch.no_grad():
    output = model(torch.randn(1, 3, 384, 512))

print("Output shape:", output.shape)
