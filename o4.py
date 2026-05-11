import numpy as np
import matplotlib.pyplot as plt

def cci(p1, r1, p2, r2, sign=1):
    """
    Implements the analytical Circle-Circle Intersection method 
    to find the joint positions.
    """
    d = np.linalg.norm(p2 - p1)
    if d > r1 + r2 or d < abs(r1 - r2) or d == 0:
        return np.array([np.nan, np.nan])
    
    a_dist = (r1**2 - r2**2 + d**2) / (2 * d)
    h = np.sqrt(max(0, r1**2 - a_dist**2))
    p3 = p1 + a_dist * (p2 - p1) / d
    
    offset_x = -h * (p2[1] - p1[1]) / d
    offset_y = h * (p2[0] - p1[0]) / d
    
    return p3 + (sign * np.array([offset_x, offset_y]))

def simulate_full_cycle():
    # Theo Jansen's canonical "Holy Numbers" (mm) 
    a, b, c, d, e, f, g = 38.0, 41.5, 39.3, 40.1, 55.8, 39.4, 36.7
    h, i, j, k, l, m = 65.7, 49.0, 50.0, 61.9, 7.8, 15.0
    scale = 5.4  # [cite: 11]

    # Fixed pivot point P relative to the crank center O(0,0)
    P = np.array([-a, l])
    
    trajectory = []
    # Simulate one full cycle (0 to 2*pi) 
    for theta in np.linspace(0, 2 * np.pi, 200):
        # Crank position (Point 1)
        p1 = np.array([m * np.cos(theta), m * np.sin(theta)])
        
        # Solving the linkage assembly using the CCI method 
        p2 = cci(P, b, p1, j, -1)
        p3 = cci(P, c, p2, e, 1)
        p4 = cci(P, d, p1, k, -1)
        p5 = cci(p3, f, p4, g, 1)
        p6 = cci(p5, i, p4, h, 1) # Endpoint/Foot (Point F)
        
        if not np.isnan(p6).any():
            trajectory.append(p6 * scale)

    return np.array(trajectory)

# --- Plotting ---
path = simulate_full_cycle()

plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('#110022')
ax.set_facecolor('#110022')

# Plot the foot trajectory 
ax.plot(path[:, 0], path[:, 1], color='#ff00ff', linewidth=3, label='Foot Trajectory (Point F)')

# Aesthetics
ax.set_title("Jansen Mechanism: Endpoint Trajectory (One Full Cycle)", fontsize=14, pad=15)
ax.set_xlabel("X (mm)", color='#aaaaaa')
ax.set_ylabel("Y (mm)", color='#aaaaaa')
ax.grid(True, alpha=0.15, linestyle='--')
ax.legend(loc='upper right')
ax.set_aspect('equal')

plt.tight_layout()
plt.show()