import numpy as np
import casadi as ca
import json

with open('monza_collocation_geometry.json', 'r') as f:
    track = json.load(f)

N = len(track['curvature'])

ds = track['ds']
C_track = track['curvature']

print(f"Loaded Monza: {N} points, ds = {ds:.2f} m, total length = {track['length']:.0f} m")

# ── Vehicle Parameters (Table 4, Perantoni & Limebeer 2014) ──
m      = 660.0      # Mass (kg)
I_z    = 450.0      # Yaw inertia (kg*m^2)
a      = 1.8        # CoM to front axle (m)
b      = 1.6        # CoM to rear axle (m)
w_f    = 0.73       # Front half-track width (m)
w_r    = 0.73       # Rear half-track width (m)
h      = 0.3        # CoM height (m)
D_roll = 0.5        # Roll moment distribution (fraction to front)

# Aerodynamics
rho    = 1.225      # Air density (kg/m^3)
A_ref  = 1.5        # Frontal area (m^2)
C_D    = 0.9        # Drag coefficient
C_L    = 3.0        # Downforce coefficient

# Pacejka tire model
pac_b  = 10.0       # Stiffness factor
pac_c  = 1.4        # Shape factor
pac_e  = -0.2       # Curvature factor
mu_y   = 1.5        # Lateral friction coefficient

# Braking
brake_bias = 0.57   # Fraction of braking on front axle

# ══════════════════════════════════════════════════════════════════════
# CasADi Symbolic Dynamics Function
# Converts time-domain vehicle model (Eq 17-19) to spatial derivatives
# using the change of independent variable (Eq 20-22, Section 3).
#
# States:  [n, e_psi, v_x, v_y, r, t]
# Controls: [delta, F_x_engine, F_x_brake]
# Parameter: kappa (track curvature at current point)
# ══════════════════════════════════════════════════════════════════════

def spatial_dynamics(state, control, kappa):
    """
    Compute dx/ds — the spatial derivatives of all state variables.

    Parameters
    ----------
    state   : CasADi MX vector [n, e_psi, v_x, v_y, r, t]
    control : CasADi MX vector [delta, F_x_engine, F_x_brake]
    kappa   : scalar, track curvature at this collocation point

    Returns
    -------
    CasADi MX vector [dn/ds, de_psi/ds, dv_x/ds, dv_y/ds, dr/ds, dt/ds]
    """
    # ── Unpack state and control ──
    n       = state[0]
    e_psi   = state[1]
    v_x     = state[2]
    v_y     = state[3]
    r       = state[4]
    # state[5] = t (elapsed time, no direct coupling)

    delta       = control[0]
    F_x_engine  = control[1]
    F_x_brake   = control[2]

    # ── Aerodynamic forces (Section 2.4) ──
    F_drag = 0.5 * rho * C_D * A_ref * v_x**2
    F_down = 0.5 * rho * C_L * A_ref * v_x**2

    # ── Load transfer (Eq 23-26) ──
    F_z_total  = m * 9.81 + F_down
    F_z0_front = F_z_total * (b / (a + b))
    F_z0_rear  = F_z_total * (a / (a + b))

    # Pitch transfer from longitudinal forces
    F_x_net    = F_x_engine - F_drag
    delta_Fz_x = (F_x_net * h) / (a + b)

    # Lateral load transfer set to 0 (algebraic loop — Section 2.3.2)
    delta_Fz_y_front = 0.0
    delta_Fz_y_rear  = 0.0

    F_z_fl = ca.fmax(0, (F_z0_front / 2) - delta_Fz_x + delta_Fz_y_front)
    F_z_fr = ca.fmax(0, (F_z0_front / 2) - delta_Fz_x - delta_Fz_y_front)
    F_z_rl = ca.fmax(0, (F_z0_rear / 2)  + delta_Fz_x + delta_Fz_y_rear)
    F_z_rr = ca.fmax(0, (F_z0_rear / 2)  + delta_Fz_x - delta_Fz_y_rear)

    # ── Slip angles (Eq A.17) ──
    # Rear wheels (unsteered)
    alpha_rl = ca.atan2(v_y - b * r, v_x + w_r * r)
    alpha_rr = ca.atan2(v_y - b * r, v_x - w_r * r)

    # Front wheels (steered — full rotation matrix)
    num_fl = ca.cos(delta) * (a * r + v_y) - ca.sin(delta) * ( w_f * r + v_x)
    den_fl = ca.cos(delta) * ( w_f * r + v_x) + ca.sin(delta) * (a * r + v_y)
    alpha_fl = ca.atan2(num_fl, den_fl)

    num_fr = ca.cos(delta) * (a * r + v_y) - ca.sin(delta) * (-w_f * r + v_x)
    den_fr = ca.cos(delta) * (-w_f * r + v_x) + ca.sin(delta) * (a * r + v_y)
    alpha_fr = ca.atan2(num_fr, den_fr)

    # ── Longitudinal tire forces ──
    # Engine drives rear only; braking split by brake_bias
    F_x_fl = -F_x_brake * brake_bias / 2
    F_x_fr = -F_x_brake * brake_bias / 2
    F_x_rl = (F_x_engine / 2) - F_x_brake * (1 - brake_bias) / 2
    F_x_rr = (F_x_engine / 2) - F_x_brake * (1 - brake_bias) / 2

    # ── Lateral tire forces — Pacejka Magic Formula (Section 2.3) ──
    def pacejka(Fz, alpha):
        D_pac = mu_y * Fz
        B_alpha = pac_b * alpha
        return D_pac * ca.sin(pac_c * ca.atan(
            B_alpha - pac_e * (B_alpha - ca.atan(B_alpha))
        ))

    F_y_fl = pacejka(F_z_fl, alpha_fl)
    F_y_fr = pacejka(F_z_fr, alpha_fr)
    F_y_rl = pacejka(F_z_rl, alpha_rl)
    F_y_rr = pacejka(F_z_rr, alpha_rr)

    # ── Total forces and yaw moment (Eq 17, 18, 19) ──
    cos_d = ca.cos(delta)
    sin_d = ca.sin(delta)

    F_x_total = (cos_d * (F_x_fr + F_x_fl) - sin_d * (F_y_fr + F_y_fl)
                 + (F_x_rr + F_x_rl) - F_drag)

    F_y_total = (sin_d * (F_x_fr + F_x_fl) + cos_d * (F_y_fr + F_y_fl)
                 + (F_y_rr + F_y_rl))

    M_z = (a * (cos_d * (F_y_fr + F_y_fl) + sin_d * (F_x_fr + F_x_fl))
           + w_f * (sin_d * F_y_fr - cos_d * F_x_fr)
           + w_f * (cos_d * F_x_fl - sin_d * F_y_fl)
           - w_r * F_x_rr + w_r * F_x_rl
           - b * (F_y_rr + F_y_rl))

    # ── Time derivatives (Newton's 2nd law + Coriolis) ──
    v_x_dot = (F_x_total / m) + v_y * r
    v_y_dot = (F_y_total / m) - v_x * r
    r_dot   = M_z / I_z

    # ── Change of variable: time -> distance (Eq 20-22) ──
    S_f = (1 - n * kappa) / (v_x * ca.cos(e_psi) - v_y * ca.sin(e_psi))

    # ── Spatial derivatives ──
    dn_ds     = (v_x * ca.sin(e_psi) + v_y * ca.cos(e_psi)) * S_f
    de_psi_ds = r * S_f - kappa
    dv_x_ds   = v_x_dot * S_f
    dv_y_ds   = v_y_dot * S_f
    dr_ds     = r_dot * S_f
    dt_ds     = S_f

    return ca.vertcat(dn_ds, de_psi_ds, dv_x_ds, dv_y_ds, dr_ds, dt_ds)

# ══════════════════════════════════════════════════════════════════════
# NLP Construction (Section 3.1)
# ══════════════════════════════════════════════════════════════════════

opti = ca.Opti()

# ── Step 1: Decision Variables ──
# X is a 6 x N matrix: each column is the state at one track point
#   Row 0: n        (lateral offset, m)
#   Row 1: e_psi    (heading error, rad)
#   Row 2: v_x      (longitudinal velocity, m/s)
#   Row 3: v_y      (lateral velocity, m/s)
#   Row 4: r        (yaw rate, rad/s)
#   Row 5: t        (elapsed time, s)
#
# U is a 3 x N matrix: each column is the control at one track point
#   Row 0: delta       (steering angle, rad)
#   Row 1: F_x_engine  (engine force, N)
#   Row 2: F_x_brake   (braking force, N)

X = opti.variable(6, N)
U = opti.variable(3, N)

# ── Step 2: Dynamics Constraints (Trapezoidal Collocation) ──
# For each interval [k, k+1], enforce:
#   X[:, k+1] - X[:, k] = (ds/2) * (f(X_k, U_k, kappa_k) + f(X_{k+1}, U_{k+1}, kappa_{k+1}))
print("Building dynamics constraints...")
for k in range(N - 1):
    f_k   = spatial_dynamics(X[:, k],   U[:, k],   C_track[k])
    f_k1  = spatial_dynamics(X[:, k+1], U[:, k+1], C_track[k+1])
    opti.subject_to(X[:, k+1] - X[:, k] == (ds / 2) * (f_k + f_k1))

# Close the loop: last point -> first point (the track is a circuit)
f_last  = spatial_dynamics(X[:, N-1], U[:, N-1], C_track[N-1])
f_first = spatial_dynamics(X[:, 0],   U[:, 0],   C_track[0])
# The state change across this final interval also obeys the ODE,
# but time is NOT periodic — it accumulates. We handle time separately.
opti.subject_to(X[:5, 0] - X[:5, N-1] == (ds / 2) * (f_last[:5] + f_first[:5]))

# ── Step 3: Bound Constraints ──
# State bounds
opti.subject_to(opti.bounded(-5.0,   X[0, :],  5.0))     # n: stay within ~5m of centerline
opti.subject_to(opti.bounded(-0.5,   X[1, :],  0.5))     # e_psi: heading error (rad)
opti.subject_to(opti.bounded(10.0,   X[2, :],  100.0))   # v_x: 10-100 m/s (~36-360 km/h)
opti.subject_to(opti.bounded(-5.0,   X[3, :],  5.0))     # v_y: lateral velocity
opti.subject_to(opti.bounded(-2.0,   X[4, :],  2.0))     # r: yaw rate
opti.subject_to(opti.bounded(0.0,    X[5, :],  300.0))    # t: elapsed time

# Control bounds
opti.subject_to(opti.bounded(-0.5,   U[0, :],  0.5))     # delta: steering angle (rad)
opti.subject_to(opti.bounded(0.0,    U[1, :],  15000.0)) # F_x_engine
opti.subject_to(opti.bounded(0.0,    U[2, :],  30000.0)) # F_x_brake

# Initial time = 0
opti.subject_to(X[5, 0] == 0)

# ── Step 4: Objective — Minimize Lap Time ──
opti.minimize(X[5, N-1])

# ── Step 5: Initial Guess ──
# A reasonable starting point helps IPOPT converge.
# Guess: constant speed of 50 m/s, on centerline, aligned with track.
v_x_guess = 50.0
for k in range(N):
    opti.set_initial(X[0, k], 0.0)                    # n = 0 (centerline)
    opti.set_initial(X[1, k], 0.0)                    # e_psi = 0 (aligned)
    opti.set_initial(X[2, k], v_x_guess)              # v_x = 50 m/s
    opti.set_initial(X[3, k], 0.0)                    # v_y = 0
    opti.set_initial(X[4, k], C_track[k] * v_x_guess) # r = kappa * v_x (track-following yaw)
    opti.set_initial(X[5, k], k * ds / v_x_guess)     # t = distance / speed

    opti.set_initial(U[0, k], 0.0)                    # delta = 0
    opti.set_initial(U[1, k], 5000.0)                 # moderate throttle
    opti.set_initial(U[2, k], 0.0)                    # no braking

# ── Step 6: Solver Configuration ──
opts = {
    'ipopt.max_iter': 5000,
    'ipopt.print_level': 5,
    'ipopt.tol': 1e-4,
    'ipopt.acceptable_tol': 1e-3,
    'print_time': True
}
opti.solver('ipopt', opts)

# ── Step 7: Solve ──
print("\n" + "="*60)
print("SOLVING — Minimum Lap Time Optimization")
print("="*60)
try:
    sol = opti.solve()
    print(f"\n*** OPTIMAL LAP TIME: {sol.value(X[5, N-1]):.2f} seconds ***\n")

    # ── Extract Results ──
    n_sol     = sol.value(X[0, :])
    e_psi_sol = sol.value(X[1, :])
    v_x_sol   = sol.value(X[2, :])
    v_y_sol   = sol.value(X[3, :])
    r_sol     = sol.value(X[4, :])
    t_sol     = sol.value(X[5, :])

    delta_sol    = sol.value(U[0, :])
    engine_sol   = sol.value(U[1, :])
    brake_sol    = sol.value(U[2, :])

    # ── Plot Speed Profile ──
    import matplotlib.pyplot as plt

    s_axis = np.linspace(0, track['length'], N)

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle('Minimum Lap Time — Monza', fontsize=16, fontweight='bold')

    # Speed
    axes[0].plot(s_axis, v_x_sol * 3.6, 'b-', linewidth=1.5)
    axes[0].set_ylabel('Speed (km/h)')
    axes[0].set_title(f'Lap Time: {t_sol[-1]:.2f} s')
    axes[0].grid(True, alpha=0.3)

    # Steering
    axes[1].plot(s_axis, np.degrees(delta_sol), 'r-', linewidth=1.0)
    axes[1].set_ylabel('Steering (deg)')
    axes[1].grid(True, alpha=0.3)

    # Engine / Brake
    axes[2].plot(s_axis, engine_sol, 'g-', linewidth=1.0, label='Engine')
    axes[2].plot(s_axis, -brake_sol, 'r-', linewidth=1.0, label='Brake')
    axes[2].set_ylabel('Force (N)')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # Racing line offset
    axes[3].plot(s_axis, n_sol, 'm-', linewidth=1.0)
    axes[3].set_ylabel('Lateral offset n (m)')
    axes[3].set_xlabel('Track distance (m)')
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('lap_time_result.png', dpi=150)
    plt.show()
    print("Results saved to lap_time_result.png")

except Exception as e:
    print(f"\nSolver failed: {e}")
    print("Extracting debug values from last iterate...")
    v_x_debug = opti.debug.value(X[2, :])
    print(f"  v_x range: {np.min(v_x_debug):.1f} - {np.max(v_x_debug):.1f} m/s")
    print(f"  Last time: {opti.debug.value(X[5, N-1]):.2f} s")
