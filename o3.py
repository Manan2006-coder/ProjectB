import numpy as np
import matplotlib.pyplot as plt

def cci(p1, r1, p2, r2, sign=1):
    """Circle-Circle Intersection helper for linkage assembly."""
    d = np.linalg.norm(p2 - p1)
    if d > r1 + r2 or d < abs(r1 - r2) or d == 0:
        return np.array([np.nan, np.nan])
    a_dist = (r1**2 - r2**2 + d**2) / (2 * d)
    h = np.sqrt(max(0, r1**2 - a_dist**2))
    p3 = p1 + a_dist * (p2 - p1) / d
    offset = np.array([-(p2[1] - p1[1]), (p2[0] - p1[0])]) * (h / d)
    return p3 + (sign * offset)

def get_trajectory(params, scale=5.4):
    """Calculates the foot trajectory for a given set of link lengths."""
    a, b, c, d, e, f, g, h, i, j, k, l, m = params
    path = []
    P = np.array([-a, l])  # Fixed pivot point
    for t in np.linspace(0, 2*np.pi, 120):
        p1 = np.array([m * np.cos(t), m * np.sin(t)]) # Crank
        p2 = cci(P, b, p1, j, -1)
        p3 = cci(P, c, p2, e, 1)
        p4 = cci(P, d, p1, k, -1)
        p5 = cci(p3, f, p4, g, 1)
        p6 = cci(p5, i, p4, h, 1)
        if not np.isnan(p6).any():
            path.append(p6 * scale)
    return np.array(path)

def compare_human_gait():
    """Plots standard vs human-like trajectories to analyze stride differences."""
    # Standard Jansen "Holy Numbers" [cite: 44-46]
    holy_numbers = [38.0, 41.5, 39.3, 40.1, 55.8, 39.4, 36.7, 65.7, 49.0, 50.0, 61.9, 7.8, 15.0]
    
    # Human-like Leg: Crank m=17.95 and adjusted e-k 
    human_numbers = [38.0, 41.5, 39.3, 40.1, 53.0, 40.5, 38.0, 67.0, 50.0, 51.5, 59.0, 7.8, 17.95]

    std_path = get_trajectory(holy_numbers)
    human_path = get_trajectory(human_numbers)

    # Visualization
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor('#0f0515')
    ax.set_facecolor('#0f0515')

    ax.plot(std_path[:, 0], std_path[:, 1], color='cyan', lw=2.5, label='Standard "Holy Numbers"')
    ax.plot(human_path[:, 0], human_path[:, 1], color='#ff00ff', lw=2.5, label='Human-Like Leg')

    # Formatting for gait analysis [cite: 49, 53]
    ax.set_title("Gait Analysis: Stride Height and Step Clearance Comparison", fontsize=14, pad=20)
    ax.set_xlabel("Horizontal Stride (mm)", color='#aaa')
    ax.set_ylabel("Vertical Clearance (mm)", color='#aaa')
    ax.grid(True, alpha=0.15, linestyle='--')
    ax.legend(frameon=True, facecolor='#1a1a1a')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    compare_human_gait()