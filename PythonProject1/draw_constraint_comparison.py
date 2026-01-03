import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.path import Path
import matplotlib.font_manager as fm

# Try to set English fonts
try:
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['axes.unicode_minus'] = False
except:
    print("Unable to set fonts, using default fonts")

# Create canvas
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
fig.suptitle('UAV Delivery Energy Constraint Comparison', fontsize=18, fontname='Times New Roman')

# Set axis titles
ax1.set_title('Existing Research Energy Constraints\n(Only Consider Current Order Completion)', fontsize=16, fontname='Times New Roman')
ax2.set_title('Our Research Energy Constraints (Consider\n Energy for Returning to Charging Station)', fontsize=16, fontname='Times New Roman')

# Set background color
ax1.set_facecolor('#f0f0f0')
ax2.set_facecolor('#f0f0f0')

# First figure - Simple constraints
warehouse_pos = (0.6, 0.85)
sender_pos1 = (0.4, 0.5)
receiver_pos1 = (0.8, 0.2)
sender_pos2 = (0.9, 0.4)  # Next order pickup point

# Draw warehouse
warehouse = plt.Circle(warehouse_pos, 0.05, color='blue', alpha=0.7)
ax1.add_patch(warehouse)
ax1.text(warehouse_pos[0]-0.02, warehouse_pos[1]+0.07, 'Warehouse', fontsize=18, fontname='Times New Roman')

# Draw pickup point
sender = plt.Circle(sender_pos1, 0.05, color='orange', alpha=0.7)
ax1.add_patch(sender)
ax1.text(sender_pos1[0]-0.02, sender_pos1[1]+0.07, 'Pickup 1', fontsize=18, fontname='Times New Roman')

# Draw delivery point
receiver = plt.Circle(receiver_pos1, 0.05, color='green', alpha=0.7)
ax1.add_patch(receiver)
ax1.text(receiver_pos1[0]-0.02, receiver_pos1[1]-0.1, 'Delivery 1', fontsize=18, fontname='Times New Roman')

# Draw next order pickup point (faded to indicate not considered)
next_sender = plt.Circle(sender_pos2, 0.05, color='orange', alpha=0.3)
ax1.add_patch(next_sender)
ax1.text(sender_pos2[0]-0.02, sender_pos2[1]+0.07, 'Pickup 2', fontsize=18, alpha=0.3, fontname='Times New Roman')

# Draw UAV path
arrow1 = patches.FancyArrowPatch(warehouse_pos, sender_pos1, 
                               color='black', linewidth=1.5,
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.1')
ax1.add_patch(arrow1)

arrow2 = patches.FancyArrowPatch(sender_pos1, receiver_pos1, 
                               color='black', linewidth=1.5,
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.1')
ax1.add_patch(arrow2)

# Path from delivery point to next pickup point (dashed line indicating energy not considered)
arrow_next = patches.FancyArrowPatch(receiver_pos1, sender_pos2, 
                                  color='black', linewidth=1.0, linestyle='--', alpha=0.3,
                                  arrowstyle='-|>', connectionstyle='arc3,rad=0.1')
ax1.add_patch(arrow_next)



# Set coordinate axes
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.axis('off')

# Second figure - Complex constraints (moved left, except warehouse, moved up 0.1)
warehouse_pos = (0.2, 0.85)  # Warehouse position unchanged
sender_pos1 = (0.0, 0.6)  # Moved up 0.1
receiver_pos1 = (0.4, 0.3)  # Moved up 0.1
sender_pos2 = (0.5, 0.5)  # Moved up 0.1
charging_station1 = (-0.1, 0.7)  # Moved up 0.1
charging_station2 = (0.5, 0.7)  # Moved up 0.1
charging_station3 = (0.0, 0.4)  # Moved up 0.1

# Set coordinate axes range
ax2.set_xlim(-0.2, 1)
ax2.set_ylim(0, 1)
ax2.axis('off')

# Draw warehouse
warehouse = plt.Circle(warehouse_pos, 0.05, color='blue', alpha=0.7)
ax2.add_patch(warehouse)
ax2.text(warehouse_pos[0]-0.02, warehouse_pos[1]+0.07, 'Warehouse', fontsize=18, fontname='Times New Roman')

# Draw pickup point
sender = plt.Circle(sender_pos1, 0.05, color='orange', alpha=0.7)
ax2.add_patch(sender)
ax2.text(sender_pos1[0]-0.02, sender_pos1[1]+0.07, 'Pickup 1', fontsize=18, fontname='Times New Roman')

# Draw delivery point
receiver = plt.Circle(receiver_pos1, 0.05, color='green', alpha=0.7)
ax2.add_patch(receiver)
ax2.text(receiver_pos1[0]-0.02, receiver_pos1[1]-0.1, 'Delivery 1', fontsize=18, fontname='Times New Roman')

# Draw next order pickup point
next_sender = plt.Circle(sender_pos2, 0.05, color='orange', alpha=0.7)
ax2.add_patch(next_sender)
ax2.text(sender_pos2[0]-0.02, sender_pos2[1], 'Pickup 2', fontsize=18, fontname='Times New Roman')

# Draw charging stations
for i, pos in enumerate([charging_station1, charging_station2, charging_station3]):
    station = plt.Circle(pos, 0.04, color='red', alpha=0.7)
    ax2.add_patch(station)
    ax2.text(pos[0]-0.04, pos[1]-0.08, f'Station {i+1}', fontsize=18, fontname='Times New Roman')

# Draw UAV main path
arrow1 = patches.FancyArrowPatch(warehouse_pos, sender_pos1, 
                               color='black', linewidth=1.5,
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.1')
ax2.add_patch(arrow1)

arrow2 = patches.FancyArrowPatch(sender_pos1, receiver_pos1, 
                               color='black', linewidth=1.5,
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.1')
ax2.add_patch(arrow2)

# Add energy check point
check_point = plt.Circle(receiver_pos1, 0.02, color='red', alpha=1.0)
ax2.add_patch(check_point)
ax2.text(receiver_pos1[0]+0.05, receiver_pos1[1], 'Energy Check', fontsize=18, color='red', fontname='Times New Roman')

# Add decision box - Adjust position
ax2.text(receiver_pos1[0]-0.15, receiver_pos1[1]-0.18, 'Energy > Next Order Need + Safety Threshold?', fontsize=18, color='red', fontname='Times New Roman')

# Draw UAV possible charging path (if energy is insufficient)
arrow3 = patches.FancyArrowPatch(receiver_pos1, charging_station3, 
                               color='blue', linewidth=1.0, linestyle='-.',
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.1')
ax2.add_patch(arrow3)
ax2.text(0.15, 0.35, 'Low Energy', fontsize=18, color='blue', fontname='Times New Roman')

# Path from charging station to next pickup point
arrow4 = patches.FancyArrowPatch(charging_station3, sender_pos2, 
                               color='blue', linewidth=1.0, linestyle='-.',
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.1')
ax2.add_patch(arrow4)

# If energy is sufficient, directly to next pickup point
arrow5 = patches.FancyArrowPatch(receiver_pos1, sender_pos2, 
                               color='green', linewidth=1.0, linestyle='--',
                               arrowstyle='-|>', connectionstyle='arc3,rad=0.1')
ax2.add_patch(arrow5)
ax2.text(0.45, 0.43, 'Sufficient Energy', fontsize=18, color='green', fontname='Times New Roman')

# Add radius circle representing flyable range
circle1 = plt.Circle(receiver_pos1, 0.3, fill=False, linestyle='--', color='gray', alpha=0.5)
ax2.add_patch(circle1)
ax2.text(receiver_pos1[0]+0.05, receiver_pos1[1]+0.25, 'Current Energy Range', fontsize=18, color='gray', fontname='Times New Roman')



plt.tight_layout()
plt.savefig("uav_energy_constraints_comparison.png", dpi=300, bbox_inches='tight')
plt.show()