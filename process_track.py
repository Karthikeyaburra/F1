import os
import numpy as np
import fastf1

# 1. Enable caching to speed up downloading telemetry
cache_dir = 'fastf1_cache'
os.makedirs(cache_dir, exist_ok=True)
fastf1.Cache.enable_cache(cache_dir)

def fetch_raw_telemetry(year=2023, event='Monza', session_type='R'):
    """
    Fetches raw GPS telemetry for the fastest lap of a given session.
    """
    print(f"Loading session: {year} {event} ({session_type})...")
    session = fastf1.get_session(year, event, session_type)
    session.load()
    
    # Pick the fastest lap of the session
    fastest_lap = session.laps.pick_fastest()
    print(f"Fastest lap driver: {fastest_lap['Driver']} - Lap time: {fastest_lap['LapTime']}")
    
    # Retrieve telemetry
    telemetry = fastest_lap.get_telemetry()
    
    # Extract X and Y (FastF1 coordinates are in meters or decimeters; we center them)
    raw_x = telemetry['X'].values / 10.0
    raw_y = telemetry['Y'].values / 10.0
    
    # Center the coordinates for numerical stability
    center_x, center_y = np.mean(raw_x), np.mean(raw_y)
    raw_x = raw_x - center_x
    raw_y = raw_y - center_y
    
    return raw_x, raw_y

def convert_to_track_frame(raw_x, raw_y, num_points = 300):
    dx = np.diff(raw_x)
    dy = np.diff(raw_y)
    raw_distance = np.sqrt(dx**2 + dy**2)

    total_length = np.sum(raw_distance)
    raw_cum_distance = np.concatenate(([0], np.cumsum(raw_distance)))

    uniform_s = np.linspace(0, total_length, num_points, endpoint=False)

    target_x = np.interp(uniform_s, raw_cum_distance, raw_x)
    target_y = np.interp(uniform_s, raw_cum_distance, raw_y)

    ds = total_length / num_points

    return target_x, target_y, ds

def initial_guesses(target_x, target_y, ds):
    dx = np.gradient(target_x, ds)
    dy = np.gradient(target_y, ds)
    
    dtheta = np.unwrap(np.arctan2(dy, dx))
    
    expected_rotation = -2 * np.pi
    dtheta_periodic = np.append(dtheta, dtheta[0] + expected_rotation)
    C = np.diff(dtheta_periodic) / ds
    
    return dtheta, C


def unpack_variables(variables, num_points):
    x = variables[0 : num_points]
    y = variables[num_points : 2 * num_points]
    theta = variables[2 * num_points : 3 * num_points]
    C = variables[3 * num_points : 4 * num_points]
    return x, y, theta, C

def objective(variables, target_x, target_y, num_points, reg_r):
    x, y, theta, C = unpack_variables(variables, num_points)
    
    # 1. Fitting error: compare direct x, y coordinates to the targets
    err_fit = np.sum((x - target_x)**2 + (y - target_y)**2)
    
    # 2. Smoothness error: difference between adjacent curvatures (periodic)
    C_periodic = np.append(C, C[0])
    C_diffs = np.diff(C_periodic)
    err_smooth = np.sum(C_diffs**2)
    
    return err_fit + reg_r * err_smooth

def collocation_constraints(variables, ds, num_points):
    x, y, theta, C = unpack_variables(variables, num_points)
    
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    expected_rotation = -2 * np.pi
    theta_next = np.roll(theta, -1)
    theta_next[-1] = theta_next[-1] + expected_rotation

    C_next = np.roll(C, -1)

    eq_x = x_next - x - 0.5 * ds * (np.cos(theta) + np.cos(theta_next))
    eq_y = y_next - y - 0.5 * ds * (np.sin(theta) + np.sin(theta_next))
    eq_theta = theta_next - theta - 0.5 * ds * (C + C_next)

    constraints = np.concatenate([eq_x, eq_y, eq_theta])

    return constraints
    
if __name__ == '__main__':
    import scipy.optimize as opt
    import matplotlib.pyplot as plt

    x, y = fetch_raw_telemetry()
    print(f"Loaded {len(x)} raw telemetry points.")
    
    # Step 1: Preprocess to uniform grid
    num_points = 300
    target_x, target_y, ds = convert_to_track_frame(x, y, num_points=num_points)
    print(f"Interpolated onto a uniform grid of {len(target_x)} points with step size ds = {ds:.3f}m.", flush=True)
    
    # Step 2: Calculate initial guesses
    theta_guess, C_guess = initial_guesses(target_x, target_y, ds)
    
    # Step 3: Pack initial guess vector [x, y, theta, C]
    x0 = np.concatenate([target_x, target_y, theta_guess, C_guess])
    
    # Step 4: Define bounds to maintain numerical stability
    bounds = (
        [(target_x[k] - 50.0, target_x[k] + 50.0) for k in range(num_points)] +
        [(target_y[k] - 50.0, target_y[k] + 50.0) for k in range(num_points)] +
        [(theta_guess[k] - np.pi, theta_guess[k] + np.pi) for k in range(num_points)] +
        [(-0.1, 0.1) for _ in range(num_points)]
    )
    
    # Step 5: Define constraints
    constraints = {
        'type': 'eq',
        'fun': lambda vars: collocation_constraints(vars, ds, num_points)
    }
    
    reg_r = 1000.0  # Smoothness regularization weight (bumped up from 10.0)
    
    # Debug: Check initial errors
    initial_fit_err = objective(x0, target_x, target_y, num_points, reg_r)
    initial_col_err = collocation_constraints(x0, ds, num_points)
    print(f"Initial guess objective cost: {initial_fit_err:.6e}", flush=True)
    print(f"Initial guess max collocation error: {np.max(np.abs(initial_col_err)):.6e} (must drive to 0)", flush=True)
    
    # Define iteration callback
    iter_count = [0]
    def callback(xk):
        iter_count[0] += 1
        # Unpack current variables to compute cost components
        xc, yc, thetac, Cc = unpack_variables(xk, num_points)
        err_fit_c = np.sum((xc - target_x)**2 + (yc - target_y)**2)
        
        Cc_periodic = np.append(Cc, Cc[0])
        Cc_diffs = np.diff(Cc_periodic)
        err_smooth_c = np.sum(Cc_diffs**2)
        
        cost = err_fit_c + reg_r * err_smooth_c
        col_err = collocation_constraints(xk, ds, num_points)
        max_col_err = np.max(np.abs(col_err))
        
        print(f"Iteration {iter_count[0]:03d} | Cost: {cost:.6e} (Fit: {err_fit_c:.4e}, Smooth: {err_smooth_c:.4e}) | Max Collocation Error: {max_col_err:.6e}", flush=True)
        
    # Step 6: Run optimization
    print("Running direct collocation optimization...", flush=True)
    res = opt.minimize(
        objective,
        x0,
        args=(target_x, target_y, num_points, reg_r),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        callback=callback,
        options={'maxiter': 200, 'disp': True}
    )
    
    if res.success:
        print("Success! Direct collocation converged successfully.")
    else:
        print("Optimization did not converge fully:", res.message)
        
    # Unpack optimized values
    x_opt, y_opt, theta_opt, C_opt = unpack_variables(res.x, num_points)
    
    # Save processed track geometry to JSON
    import json
    track_data = {
        'x': x_opt.tolist(),
        'y': y_opt.tolist(),
        'theta': theta_opt.tolist(),
        'curvature': C_opt.tolist(),
        'ds': ds,
        'length': ds * num_points
    }
    with open('monza_collocation_geometry.json', 'w') as f:
        json.dump(track_data, f, indent=4)
    print("Saved geometry to monza_collocation_geometry.json")
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Track map comparison
    ax1.plot(x, y, 'ro', alpha=0.3, label='Raw Telemetry GPS')
    ax1.plot(x_opt, y_opt, 'b-', linewidth=2, label='Direct Collocation')
    ax1.plot(x_opt[0], y_opt[0], 'go', markersize=10, label='Start/Finish Line')
    ax1.set_title("Monza Circuit - Direct Collocation Fitting")
    ax1.set_xlabel("X (meters)")
    ax1.set_ylabel("Y (meters)")
    ax1.axis('equal')
    ax1.legend()
    ax1.grid(True)
    
    # Plot 2: Curvature vs Distance
    s_grid = np.arange(num_points) * ds
    ax2.plot(s_grid, C_opt, 'k-', linewidth=2)
    ax2.set_title("Curvature C(s) vs Distance s")
    ax2.set_xlabel("Distance s (meters)")
    ax2.set_ylabel("Curvature (1/m)")
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('monza_collocation.png')
    print("Saved plots to monza_collocation.png")



