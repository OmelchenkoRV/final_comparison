# test_matplotlib.py
import matplotlib

matplotlib.use("Agg")
import os

import matplotlib.pyplot as plt
import numpy as np

# Print diagnostics
print(f"Matplotlib backend: {matplotlib.get_backend()}")
print(f"Current working directory: {os.getcwd()}")

# Create output directory
output_dir = os.path.join(os.getcwd(), "test_output")
os.makedirs(output_dir, exist_ok=True)
print(f"Created output directory: {output_dir}")

# Create a simple figure
fig, ax = plt.subplots()
x = np.linspace(0, 10, 100)
y = np.sin(x)
ax.plot(x, y)
ax.set_title("Test Figure")
ax.grid(True)

# Save it
output_path = os.path.join(output_dir, "test_figure.png")
print(f"Saving figure to: {output_path}")

try:
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Figure saved successfully to {output_path}")
    print(f"File exists: {os.path.exists(output_path)}")
    print(f"File size: {os.path.getsize(output_path)} bytes")
except Exception as e:
    print(f"Error saving figure: {e}")

print("Test complete")
