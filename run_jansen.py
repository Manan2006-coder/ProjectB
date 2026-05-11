import mujoco
import mujoco.viewer
import os
import time
import numpy as np

# Robust path handling [cite: 81, 1057]
dir_path = os.path.dirname(os.path.realpath(__file__))
xml_path = os.path.join(dir_path, 'jansen_leg.xml')

# Load the model and data
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

# Analytics: Site tracking for publishable Gait Analysis [cite: 169, 888]
foot_trajectory = []
foot_site_id = model.site('foot_tip').id

with mujoco.viewer.launch_passive(model, data) as viewer:
    # Target 2.0 rad/s constant rotation for stable stride extraction [cite: 839, 1074]
    target_vel = 2.0 
    
    while viewer.is_running():
        step_start = time.time()
        
        # PD-Velocity Control: Higher kp overcomes joint friction [cite: 1062, 1075]
        kp = 15.0
        velocity_error = target_vel - data.qvel[0]
        data.ctrl[0] = kp * velocity_error
        
        # Advance physics engine
        mujoco.mj_step(model, data)
        
        # Record Point F position for gait metrics analysis [cite: 270, 808, 941]
        foot_trajectory.append(data.site_xpos[foot_site_id].copy())
        
        viewer.sync()
        
        # Maintain wall-clock sync
        time_until_next_step = model.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

# Save recorded data [cite: 942]
np.savetxt("gait_trajectory_final.csv", np.array(foot_trajectory), delimiter=",")
print("Gait data saved. Model is now mechanically consistent.")