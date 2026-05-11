import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

def cci(p1, r1, p2, r2, sign=1):
    """Circle-Circle Intersection to find joint positions."""
    d = np.linalg.norm(p2 - p1)
    if d > r1 + r2 or d < abs(r1 - r2) or d == 0:
        return np.array([np.nan, np.nan])
    
    a = (r1**2 - r2**2 + d**2) / (2 * d)
    h = np.sqrt(abs(r1**2 - a**2))
    p3 = p1 + a * (p2 - p1) / d
    
    offset_x = -h * (p2[1] - p1[1]) / d
    offset_y = h * (p2[0] - p1[0]) / d
    
    if sign == 1:
        return np.array([p3[0] + offset_x, p3[1] + offset_y])
    else:
        return np.array([p3[0] - offset_x, p3[1] - offset_y])

def get_foot_trajectory(a, b, c, d, e, f, g, h_link, i, j, k, l, m, scale=5.4):
    """Simulates the Jansen mechanism and returns the foot path."""
    path = []
    P = np.array([-a, l]) # Fixed pivot
    
    for t in np.linspace(0, 2*np.pi, 100):
        p1 = np.array([m*np.cos(t), m*np.sin(t)]) # Crank point
        
        p2 = cci(P, b, p1, j, -1)
        if np.isnan(p2[0]): return None
        
        p3 = cci(P, c, p2, e, 1)
        if np.isnan(p3[0]): return None
        
        p4 = cci(P, d, p1, k, -1)
        if np.isnan(p4[0]): return None
        
        p5 = cci(p3, f, p4, g, 1)
        if np.isnan(p5[0]): return None
        
        p6 = cci(p5, i, p4, h_link, 1)
        if np.isnan(p6[0]): return None
        
        path.append(p6 * scale)
        
    return np.array(path)

def calculate_score(path):
    """Calculates the score based on the formula provided in the script."""
    if path is None or len(path) < 10:
        return 1e6 
        
    dt = 2 * np.pi / len(path)
    vy = np.gradient(path[:, 1], dt)
    
    min_y = np.min(path[:, 1])
    max_y = np.max(path[:, 1])
    min_x = np.min(path[:, 0])
    max_x = np.max(path[:, 0])
    
    L_stride = max_x - min_x
    H_max = max_y - min_y
    
    y_threshold = min_y + H_max * 0.15
    stance_idx = path[:, 1] <= y_threshold
    stance_points = path[stance_idx]
    
    if len(stance_points) < 2: 
        return 1e6
    
    delta_H_stance = np.max(stance_points[:, 1]) - np.min(stance_points[:, 1])
    
    stance_vy = vy[stance_idx]
    delta_V_low = np.max(stance_vy) - np.min(stance_vy)
    
    score = 3 * delta_H_stance + 1.5 * delta_V_low + 0.15 * H_max - 0.7 * L_stride
    return score

def run_optimization_and_plot():
    # Standard Theo Jansen "Holy Numbers"
    initial_params = [38.0, 41.5, 39.3, 40.1, 55.8, 39.4, 36.7, 65.7, 49.0, 50.0, 61.9, 7.8, 15.0]
    
    bounds = [(p * 0.85, p * 1.15) for p in initial_params]
    
    def objective(params):
        path = get_foot_trajectory(*params)
        if path is None:
            return 1e6  
        score = calculate_score(path) 
        
        min_x, max_x = np.min(path[:, 0]), np.max(path[:, 0])
        stride_len = max_x - min_x
        
        if stride_len < 300:
            score += 1000 + (300 - stride_len) * 10
            
        return score

    print("Running optimization sweep (Nelder-Mead)...")
    res = minimize(objective, initial_params, method='Nelder-Mead', bounds=bounds, options={'maxiter': 500})
    
    print("\nOptimization Complete!")
    print(f"Final Score: {res.fun:.2f}")
    print("\nOptimized Parameters (Holy Numbers):")
    
    labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm (Crank)']
    for label, val in zip(labels, res.x):
        print(f"  {label}: {val:.1f}")

    # ==========================================
    # --- NEW PLOTTING SECTION ---
    # ==========================================
    print("\nGenerating comparison plot...")
    
    # Calculate both paths to plot them
    original_path = get_foot_trajectory(*initial_params)
    optimized_path = get_foot_trajectory(*res.x)

    if original_path is not None and optimized_path is not None:
        # Set up a dark background for the plot (similar to the ones you uploaded)
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#110022')
        ax.set_facecolor('#110022')
        
        # Plot Original
        ax.plot(original_path[:, 0], original_path[:, 1], color='cyan', linewidth=2, label='Original (Theo Jansen)')
        
        # Plot Optimized
        ax.plot(optimized_path[:, 0], optimized_path[:, 1], color='magenta', linewidth=2, label='Optimized (Smoother Stance)')
        
        ax.set_title("Gait Comparison: Original vs Optimized", color='white')
        ax.set_xlabel("X (mm)", color='white')
        ax.set_ylabel("Y (mm)", color='white')
        ax.grid(True, alpha=0.2)
        ax.legend()
        
        plt.tight_layout()
        
        # Save the image to your folder and then open it
        plt.savefig('optimized_gait_comparison.png', facecolor=fig.get_facecolor(), edgecolor='none')
        print("Plot saved as 'optimized_gait_comparison.png'. Opening window...")
        
        plt.show() # This pops up the interactive image window
    else:
        print("Error: Could not generate valid paths for plotting.")

if __name__ == "__main__":
    run_optimization_and_plot()