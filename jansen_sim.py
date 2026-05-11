import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import os

# =============================================================================
# Visual Configuration
# =============================================================================
plt.style.use('dark_background')
BG_PURPLE = '#1a002a'
NEON_COLORS = ['#39FF14', '#00FFFF', '#FF00FF', '#FFFF00', '#FF5F1F', '#7DF9FF', '#CCFF00']

# =============================================================================
# 1. KINEMATICS ENGINE
# =============================================================================
class JansenMechanism:
    def __init__(self, scale=5.4):
        """Initializes the mechanism with Theo Jansen's canonical 'Holy Numbers'."""
        self.scale = scale
        self.links = {
            'a': 38.0, 'b': 41.5, 'c': 39.3, 'd': 40.1, 'e': 55.8, 'f': 39.4,
            'g': 36.7, 'h': 65.7, 'i': 49.0, 'j': 50.0, 'k': 61.9, 'l': 7.8,
            'm': 15.0 # Crank length
        }

    def solve_cci(self, c1, r1, c2, r2, branch='+'):
        """Analytical Circle-Circle Intersection to ensure exact loop closure."""
        d_vec = c2 - c1
        d = np.linalg.norm(d_vec)
        
        # Check if linkage can physically assemble
        if d == 0.0 or d > r1 + r2 or d < abs(r1 - r2): 
            return None
            
        p = (r1**2 - r2**2 + d**2) / (2.0 * d)
        h = np.sqrt(max(0, r1**2 - p**2))
        mid = c1 + p * d_vec / d
        perp = np.array([-d_vec[1] / d, d_vec[0] / d])
        
        return mid + h * perp if branch == '+' else mid - h * perp

    def get_pose(self, theta):
        """Sequence-based loop closure solving."""
        L = {k: v * self.scale for k, v in self.links.items()}
        
        # Fixed pivots
        O = np.array([0.0, 0.0])
        P = np.array([-L['a'], -L['l']])
        
        # Driven Crank Tip
        C = O + L['m'] * np.array([-np.cos(theta), np.sin(theta)])
        
        # Loop Closures
        B_up = self.solve_cci(C, L['j'], P, L['b'], branch='-')
        D_up = self.solve_cci(B_up, L['c'], P, L['d'], branch='-') if B_up is not None else None
        
        B_lo = self.solve_cci(C, L['e'], P, L['f'], branch='+')
        D_lo = self.solve_cci(B_lo, L['g'], D_up, L['h'], branch='+') if (B_lo is not None and D_up is not None) else None
        
        # Foot End-Effector
        F = self.solve_cci(B_lo, L['i'], D_lo, L['k'], branch='+') if (B_lo is not None and D_lo is not None) else None
        
        if F is None: 
            return None
            
        return {'O':O, 'P':P, 'C':C, 'B_up':B_up, 'D_up':D_up, 'B_lo':B_lo, 'D_lo':D_lo, 'F':F}

# =============================================================================
# 2. DELIVERABLE GENERATORS
# =============================================================================
def generate_foot_trajectory(jm):
    """Generates foot_trajectory.png with neon styling."""
    print("[1/4] Generating foot trajectory plot...")
    thetas = np.linspace(0, 2*np.pi, 360)
    pts = np.array([jm.get_pose(th)['F'] for th in thetas if jm.get_pose(th)])
    
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_PURPLE)
    ax.set_facecolor(BG_PURPLE)
    ax.plot(pts[:, 0], pts[:, 1], color='#FF00FF', lw=2.5, label='Foot Tip Path')
    ax.fill_between(pts[:, 0], pts[:, 1], color='#FF00FF', alpha=0.1)
    
    ax.set_title("Foot Trajectory (Point F)", color='white', fontsize=14)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.axis('equal')
    ax.grid(alpha=0.1)
    
    plt.savefig("foot_trajectory.png", facecolor=BG_PURPLE, dpi=150)
    plt.close()

def generate_gait_comparison(jm):
    """Generates gait_comparison.png against a literature-inspired path."""
    print("[2/4] Generating gait comparison plot...")
    pts = np.array([jm.get_pose(th)['F'] for th in np.linspace(0, 2*np.pi, 360) if jm.get_pose(th)])
    stride, height = np.ptp(pts[:,0]), np.ptp(pts[:,1])
    
    t = np.linspace(0, 2*np.pi, 200)
    rx = (stride/2) * np.cos(t)
    ry = np.maximum((height/2) * np.sin(t), 0.05 * np.sin(2*t))
    
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_PURPLE)
    ax.set_facecolor(BG_PURPLE)
    
    # Center the simulated trajectory to match the reference curve
    ax.plot(pts[:,0] - pts[:,0].mean(), pts[:,1] - pts[:,1].min(), color='#00FFFF', lw=2, label='Simulated Jansen')
    ax.plot(rx, ry, 'r--', alpha=0.8, label='Reference Gait Curve')
    
    ax.set_title("Gait Comparison: Jansen vs Reference", color='white')
    ax.legend(facecolor=BG_PURPLE, edgecolor='white', labelcolor='white')
    ax.axis('equal')
    ax.grid(alpha=0.1)
    
    plt.savefig("gait_comparison.png", facecolor=BG_PURPLE, dpi=150)
    plt.close()

def generate_parameter_sweeps(jm):
    """Generates link_variation_h.png and link_variation_m.png."""
    print("[3/4] Generating parameter sweep plots...")
    sweeps = [
        ('h', [62.0, 65.7, 69.5], 'link_variation_h.png'), 
        ('m', [12.0, 15.0, 18.0], 'link_variation_m.png')
    ]
    
    for param, vals, fname in sweeps:
        fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_PURPLE)
        ax.set_facecolor(BG_PURPLE)
        
        for v, col in zip(vals, NEON_COLORS):
            jm.links[param] = v
            pts = np.array([jm.get_pose(th)['F'] for th in np.linspace(0, 2*np.pi, 180) if jm.get_pose(th)])
            if len(pts) > 0:
                ax.plot(pts[:,0], pts[:,1], color=col, lw=2, label=f"{param} = {v:.1f}")
                
        # Reset to nominal Jansen value safely
        jm.links[param] = vals[1] 
        
        ax.set_title(f"Effect of Varying Link '{param}' on Stride", color='white')
        ax.legend(facecolor=BG_PURPLE, edgecolor='white', labelcolor='white')
        ax.axis('equal')
        ax.grid(alpha=0.1)
        
        plt.savefig(fname, facecolor=BG_PURPLE, dpi=150)
        plt.close()

def generate_smooth_animation(jm, n_frames=120):
    """Generates mechanism_animation.gif with visible white axes and trajectory."""
    print("[4/4] Rendering smooth animation with white axes and trajectory (this may take a moment)...")
    thetas = np.linspace(0, 2*np.pi, n_frames)
    frames = []
    foot_history = []  # Added to track the foot trajectory
    
    # High-visibility neon palette for dark background
    edges = [
        ('O','C','#FF00FF'), ('O','P','#00FFFF'), ('C','B_up','#FFFF00'), ('P','B_up','#39FF14'),
        ('B_up','D_up','#FF5F1F'), ('P','D_up','#7DF9FF'), ('C','B_lo','#39FF14'), ('P','B_lo','#FFFF00'),
        ('B_lo','D_lo','#FF00FF'), ('D_up','D_lo','#00FFFF'), ('B_lo','F','#39FF14'), ('D_lo','F','#00FFFF')
    ]
    
    for th in thetas:
        pose = jm.get_pose(th)
        if pose:
            foot_history.append(pose['F'])  # Record the foot position
            
            fig, ax = plt.subplots(figsize=(7, 7), facecolor=BG_PURPLE)
            ax.set_facecolor(BG_PURPLE)
            
            # Explicitly draw white X and Y axes through origin
            ax.axhline(0, color='white', lw=1.5, zorder=1)
            ax.axvline(0, color='white', lw=1.5, zorder=1)
            
            # --- DRAW WHITE TRAJECTORY ---
            if len(foot_history) > 1:
                path_pts = np.array(foot_history)
                ax.plot(path_pts[:, 0], path_pts[:, 1], color='white', lw=1.8, zorder=2, alpha=0.85)
            
            # Draw links with thick lines (zorder bumped to stay on top of trajectory)
            for s, e, c in edges: 
                ax.plot([pose[s][0], pose[e][0]], [pose[s][1], pose[e][1]], color=c, lw=4.5, solid_capstyle='round', zorder=3)
                
            # Draw moving joints as small white dots
            for j in pose.values(): 
                ax.plot(j[0], j[1], 'wo', ms=4, zorder=4)
                
            # Fixed pivots as large white squares
            ax.plot(pose['O'][0], pose['O'][1], 'ws', ms=8, zorder=4)
            ax.plot(pose['P'][0], pose['P'][1], 'ws', ms=8, zorder=4)
            
            # Set limits and grid configuration
            ax.set_xlim(-600, 200)
            ax.set_ylim(-650, 200)
            ax.set_aspect('equal')
            
            # Style the axes bounding box, labels, and grid to be white
            ax.set_xlabel("X (mm)", color='white', fontsize=11)
            ax.set_ylabel("Y (mm)", color='white', fontsize=11)
            ax.tick_params(colors='white')
            ax.grid(color='white', alpha=0.15)
            
            for spine in ax.spines.values():
                spine.set_color('white')
            
            # Capture frame buffer
            fig.canvas.draw()
            image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            frames.append(image)
            plt.close(fig)
            
    # Save with high frame rate for smooth motion
    imageio.mimsave('mechanism_animation.gif', frames, duration=0.03, loop=0)

# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    print("="*60)
    print(" IE410 Project Part B - Jansen Mechanism (Neon Dark Mode)")
    print("="*60)
    
    solver = JansenMechanism()
    
    generate_foot_trajectory(solver)
    generate_gait_comparison(solver)
    generate_parameter_sweeps(solver)
    generate_smooth_animation(solver)
    
    print("\nDone. Check your directory for the PNG plots and smooth GIF.")

"""
score = 3 * stance_height_variation \
      + 1.5 * low_phase_vertical_variation \
      + 0.15 * max_foot_height \
      - 0.7 * stride_length
    for humen like leg 
self.links = {
    'a': 38.0, 'b': 41.5, 'c': 39.3, 'd': 40.1,
    'e': 54.25, 'f': 41.07, 'g': 39.98, 'h': 68.10,
    'i': 53.63, 'j': 48.56, 'k': 63.20, 'l': 7.8,
    'm': 17.95
}
"""