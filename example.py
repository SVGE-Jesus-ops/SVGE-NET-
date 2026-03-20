import numpy as np
from svge_net import SVGENet

# Create sample input
data = np.random.randn(100)

# Initialize model
model = SVGENet(shape=(16,16,16), T=15, seed=42)

# Run SVGE-Net
output = model.forward(data)

print("SVGE-Net Output:")
print(output)
