# ============================
# SVGE-Net Core Kernel
# Author: Jesus Sergio Victor Galvan Enriquez (2026)
# "Stochastic Vector Gradient Evolution: 4D to 3D Vortex Projections and Dynamic Visualization"
# ============================

import numpy as np
from scipy.ndimage import uniform_filter


class SVGENet:
    def __init__(self,
                 shape=(16, 16, 16),
                 T=10,
                 alpha=1.0,
                 beta=0.3,
                 gamma=0.9,
                 m_min=0.1,
                 m_max=2.0,
                 sigma_0=0.1,
                 sigma_min=0.01,
                 V_max=1.5,
                 seed=None):

        if seed is not None:
            np.random.seed(seed)

        self.shape = shape
        self.T = T
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.m_min = m_min
        self.m_max = m_max
        self.sigma_0 = sigma_0
        self.sigma_min = sigma_min
        self.V_max = V_max

        # Core state
        self.V = np.zeros(shape + (3,))
        self.m = np.ones_like(self.V)
        self.sigma_eta = np.ones_like(self.V) * sigma_0

    # ----------------------------
    # Input Encoding
    # ----------------------------
    def encode(self, data):
        flat = np.tanh(np.array(data).flatten())

        total_voxels = np.prod(self.shape)
        for i in range(min(len(flat), total_voxels)):
            idx = np.unravel_index(i, self.shape)
            self.V[idx] = flat[i % len(flat)]

    # ----------------------------
    # Evolution Step
    # ----------------------------
    def step(self):
        # 1. Nonlinear transform
        u = np.tanh(self.alpha * self.V)

        # 2. Spatial coupling
        neighbor = uniform_filter(self.V, size=(3, 3, 3, 1))

        # 3. Fusion
        y = np.tanh(u + 0.5 * self.V + neighbor)

        # 4. Confidence
        conf = np.clip(0.5 * np.abs(self.V), 0, 1)

        # 5. Adaptive gain
        self.m = self.gamma * self.m + (1 - self.gamma) * conf
        self.m = np.clip(self.m * (1 + 0.1 * conf), self.m_min, self.m_max)

        z = y * self.m

        # 6. Noise (adaptive)
        self.sigma_eta = np.clip(self.sigma_0 * (1 - conf), self.sigma_min, self.sigma_0)
        noise = np.random.normal(0, 1, size=z.shape) * self.sigma_eta

        # 7. Recurrence
        V_new = (1 - self.beta) * z + self.beta * self.V + noise

        # 8. Stability clipping
        self.V = np.clip(V_new, -self.V_max, self.V_max)

    # ----------------------------
    # Full Evolution
    # ----------------------------
    def evolve(self):
        for _ in range(self.T):
            self.step()

    # ----------------------------
    # Readout
    # ----------------------------
    def readout(self, mode="mean"):
        if mode == "mean":
            return np.mean(self.V, axis=(0, 1, 2))

        elif mode == "energy":
            return np.sum(self.V ** 2)

        elif mode == "flatten":
            return self.V.flatten()

        else:
            raise ValueError("Invalid readout mode")

    # ----------------------------
    # Forward Pass
    # ----------------------------
    def forward(self, data, readout_mode="mean"):
        self.encode(data)
        self.evolve()
        return self.readout(readout_mode)


# ============================
# Example Usage
# ============================
if __name__ == "__main__":
    # Dummy input
    data = np.random.randn(100)

    model = SVGENet(shape=(16, 16, 16), T=15, seed=42)

    output = model.forward(data)

    print("SVGE-Net Output:")
    print(output)
