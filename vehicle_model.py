from dataclasses import dataclass
import numpy as np

@dataclass
class VehicleParameters:
    """
    Physical parameters of the Formula One car based on Perantoni & Limebeer (2014).
    These values dictate the rigid body dynamics and tire behavior.
    """

    w_f: float = 0.73       # Front half-track width (m)
    w_r: float = 0.73       # Rear half-track width (m)
    h: float = 0.3          # Center of mass height (m)
    D_roll: float = 0.5     # Roll moment distribution (50% front)

    # Mass and Inertia
    m: float = 660.0        # Mass of the car (kg) - 2014 era weight
    I_z: float = 450.0      # Yaw moment of inertia (kg * m^2)
    
    # Geometry (Center of Mass to Axles)
    a: float = 1.8          # Distance from CoM to front axle (m)
    b: float = 1.6          # Distance from CoM to rear axle (m)
    
    # Aerodynamics
    rho: float = 1.225      # Air density (kg/m^3)
    A: float = 1.5          # Frontal area (m^2)
    C_D: float = 0.9        # Drag coefficient
    C_L: float = 3.0        # Lift (downforce) coefficient
    
    # Pacejka Tire Magic Formula Coefficients (Baseline approximations)
    pacejka_b: float = 10.0 # Stiffness factor
    pacejka_c: float = 1.4  # Shape factor
    pacejka_e: float = -0.2 # Curvature factor
    mu_y: float = 1.5       # Baseline lateral friction coefficient

    #fraction of braking force on front axle
    brake_bias : float = 0.57

def compute_aero_forces(params: VehicleParameters, v_x: float) -> tuple[float, float]:
    F_drag = 0.5 * params.rho * params.C_D * params.A * v_x**2
    F_down = 0.5 * params.rho * params.C_L * params.A * v_x**2
    return F_drag, F_down

def pacejka_lateral_force(params: VehicleParameters, F_z: float, alpha: float) -> float:
    D = params.mu_y * F_z
    F_y = D * np.sin(params.pacejka_c * np.arctan(params.pacejka_b * alpha - params.pacejka_e * (params.pacejka_b * alpha - np.arctan(params.pacejka_b * alpha))))
    return F_y

def compute_slip_angles(params: VehicleParameters, v_x: float, v_y: float, r: float, delta: float) -> tuple[float, float, float, float]:
    """Eq A.17: Individual slip angles for all 4 wheels."""
    # Rear wheels (unsteered)
    alpha_rl = np.arctan((v_y - params.b * r) / (v_x + params.w_r * r))
    alpha_rr = np.arctan((v_y - params.b * r) / (v_x - params.w_r * r))
    
    # Front wheels (steered — full rotation matrix projection)
    num_fl = np.cos(delta) * (params.a * r + v_y) - np.sin(delta) * (params.w_f * r + v_x)
    den_fl = np.cos(delta) * (params.w_f * r + v_x) + np.sin(delta) * (params.a * r + v_y)
    alpha_fl = np.arctan(num_fl / den_fl)

    num_fr = np.cos(delta) * (params.a * r + v_y) - np.sin(delta) * (-params.w_f * r + v_x)
    den_fr = np.cos(delta) * (-params.w_f * r + v_x) + np.sin(delta) * (params.a * r + v_y)
    alpha_fr = np.arctan(num_fr / den_fr)

    return alpha_fl, alpha_fr, alpha_rl, alpha_rr

# TODO: compute_load_transfer (Eq 23-26)
# TODO: equations_of_motion rewritten for 4-wheel model (Eq 17, 18, 19)

def compute_load_transfer(params:VehicleParameters,F_down:float, F_x_total:float, F_y_total:float) -> tuple[float, float, float, float]:
    F_z_total = (params.m * 9.81 + F_down)
    
    F_z0_front = F_z_total * (params.b / (params.a + params.b))
    F_z0_rear  = F_z_total * (params.a / (params.a + params.b))

    delta_F_z_x = (F_x_total * params.h)/(params.a + params.b)

    delta_F_z_y_front = (F_y_total * params.h / (2 * params.w_f)) * params.D_roll
    delta_F_z_y_rear  = (F_y_total * params.h / (2 * params.w_r)) * (1.0 - params.D_roll)

    F_z_fl = (F_z0_front / 2) - delta_F_z_x + delta_F_z_y_front
    F_z_fr = (F_z0_front / 2) - delta_F_z_x - delta_F_z_y_front
    F_z_rl = (F_z0_rear / 2)  + delta_F_z_x + delta_F_z_y_rear
    F_z_rr = (F_z0_rear / 2)  + delta_F_z_x - delta_F_z_y_rear
    return max(0.0, F_z_fl), max(0.0, F_z_fr), max(0.0, F_z_rl), max(0.0, F_z_rr)

def equations_of_motion(params: VehicleParameters, v_x: float, v_y:float, r:float, delta:float, F_x_engine: float, F_x_brake: float)-> tuple[float, float, float]:
    F_drag, F_down = compute_aero_forces(params, v_x)

    F_z_fl, F_z_fr, F_z_rl, F_z_rr = compute_load_transfer(params, F_down,F_x_engine - F_drag, 0.0)

    alpha_fl, alpha_fr, alpha_rl, alpha_rr = compute_slip_angles(params, v_x, v_y, r, delta)
    
    F_x_fl = -F_x_brake * params.brake_bias/2
    F_x_fr = -F_x_brake * params.brake_bias/2

    F_x_rl = (F_x_engine / 2) - F_x_brake * (1-params.brake_bias) / 2
    F_x_rr = (F_x_engine / 2) - F_x_brake * (1-params.brake_bias) / 2

    F_y_fl = pacejka_lateral_force(params, F_z_fl, alpha_fl)
    F_y_fr = pacejka_lateral_force(params, F_z_fr, alpha_fr)
    F_y_rl = pacejka_lateral_force(params, F_z_rl, alpha_rl)
    F_y_rr = pacejka_lateral_force(params, F_z_rr, alpha_rr)

    F_x_total = np.cos(delta) * (F_x_fr + F_x_fl) - np.sin(delta) * (F_y_fr + F_y_fl) + (F_x_rr + F_x_rl) - F_drag
    F_y_total = np.sin(delta) * (F_x_fr + F_x_fl) + np.cos(delta) * (F_y_fr + F_y_fl) + (F_y_rr + F_y_rl)

    M_z = params.a * (np.cos(delta) * (F_y_fr + F_y_fl) + np.sin(delta) * (F_x_fr + F_x_fl)) + params.w_f * (np.sin(delta) * F_y_fr - np.cos(delta) * F_x_fr) - params.w_r*F_x_rr + params.w_f * (np.cos(delta) * F_x_fl - np.sin(delta) * F_y_fl) + params.w_r * F_x_rl - params.b * (F_y_rr + F_y_rl)

    r_dot = M_z / params.I_z
    v_x_dot = (F_x_total / params.m) + (v_y * r)
    v_y_dot = (F_y_total / params.m) - (v_x * r)
    
    return v_x_dot, v_y_dot, r_dot

if __name__ == "__main__":
    params = VehicleParameters()
    
    print("--- SCENARIO 1: Driving Straight at 180 km/h (Engine Only) ---")
    ax, ay, r_dot = equations_of_motion(params, v_x=50.0, v_y=0.0, r=0.0, delta=0.0, F_x_engine=5000.0, F_x_brake=0.0)
    print(f"Forward Accel: {ax:.2f} m/s^2, Sideways: {ay:.2f} m/s^2, Yaw Accel: {r_dot:.2f} rad/s^2\n")

    print("--- SCENARIO 2: Heavy Braking and Turning Left ---")
    ax, ay, r_dot = equations_of_motion(params, v_x=50.0, v_y=0.0, r=0.0, delta=0.087, F_x_engine=0.0, F_x_brake=15000.0)
    print(f"Forward Accel: {ax:.2f} m/s^2, Sideways: {ay:.2f} m/s^2, Yaw Accel: {r_dot:.2f} rad/s^2\n")