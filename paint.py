import matplotlib.pyplot as plt
import numpy as np

# Set font to Times New Roman
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']

# Data
alpha_values = [0.1, 0.2, 0.3, 0.4, 0.5]

# rSum values for MSCOCO and Flickr30K
mscoco_rsum = [534.3, 547.6, 544.7, 542.4, 540.0]
flickr_rsum = [503.6, 514.6, 512.0, 510.2, 508.2]

# Create figure and axis
fig, ax = plt.subplots(figsize=(8, 6))

# Plot lines with different styles and markers
line1, = ax.plot(alpha_values, mscoco_rsum, 'b-o', label='MSCOCO', 
                 linewidth=2, markersize=8, markerfacecolor='white', markeredgewidth=2)
line2, = ax.plot(alpha_values, flickr_rsum, 'r--s', label='Flickr30K', 
                 linewidth=2, markersize=8, markerfacecolor='white', markeredgewidth=2)

# Add labels
ax.set_xlabel('(d)α', fontsize=12)
ax.set_ylabel('rSum', fontsize=12)

# Set x-axis ticks to exact alpha values
ax.set_xticks(alpha_values)

# Add legend
ax.legend(fontsize=10, framealpha=1)

# Add grid
ax.grid(True, linestyle=':', alpha=0.6)

# Highlight peak performance points
ax.scatter([0.2], [547.6], s=100, facecolors='none', edgecolors='b', linewidths=2)
ax.scatter([0.2], [514.6], s=100, facecolors='none', edgecolors='r', linewidths=2)

# Adjust layout
plt.tight_layout()

# Show plot
plt.show()