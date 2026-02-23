import numpy as np

# Set random seed for reproducibility (optional)
np.random.seed(42)

# Inputs (same structure as the previous network)
i1 = 0.05
i2 = 0.10

# Biases
b1 = 0.5   # hidden layer bias
b2 = 0.7   # output layer bias

# Initialize weights randomly in [-0.5, 0.5]
w1, w2, w3, w4 = np.random.uniform(-0.5, 0.5, 4)  # input -> hidden
w5, w6, w7, w8 = np.random.uniform(-0.5, 0.5, 4)  # hidden -> output

# ---- Forward Pass ----

# Hidden layer
net_h1 = w1 * i1 + w2 * i2 + b1
net_h2 = w3 * i1 + w4 * i2 + b1

out_h1 = np.tanh(net_h1)
out_h2 = np.tanh(net_h2)

# Output layer
net_o1 = w5 * out_h1 + w6 * out_h2 + b2
net_o2 = w7 * out_h1 + w8 * out_h2 + b2

out_o1 = np.tanh(net_o1)
out_o2 = np.tanh(net_o2)

# Print results
print("Weights:")
print(f"w1={w1:.4f}, w2={w2:.4f}, w3={w3:.4f}, w4={w4:.4f}")
print(f"w5={w5:.4f}, w6={w6:.4f}, w7={w7:.4f}, w8={w8:.4f}")

print("\nNetwork Outputs:")
print(f"Output o1 = {out_o1}")
print(f"Output o2 = {out_o2}")