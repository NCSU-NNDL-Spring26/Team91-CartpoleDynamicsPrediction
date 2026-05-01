import matplotlib.pyplot as plt
import numpy as np

old = [0.06, 0.07, 0.04, 0.09, 0.008025]
new = [0.02, 0.06, 0.04, 0.05, 0.003171]

labels = ['x', 'x_dot', 'theta', 'theta_dot', 'MSE']

# Positions for groups
x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(10, 6))

# Old model bars
plt.bar(
    x - width/2,
    old,
    width,
    label='Old Model',
    color='grey'
)

# New model bars
plt.bar(
    x + width/2,
    new,
    width,
    label='New Model',
    color='blue'
)

# Formatting
plt.xticks(x, labels)
plt.ylabel('Error')
plt.title('Model Comparison by State Component')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.show()