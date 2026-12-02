import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from scipy.optimize import minimize
from tqdm.auto import tqdm


# ============================================================
# 1. SYSTEM PARAMETERS
# ============================================================

G = 6.67430e-11
AU = 1.495978707e11
YEAR = 365.25 * 24 * 3600
M_SUN = 1.98847e30

# 1 AU/year^2 expressed in m/s^2
AU_YEAR2_TO_MS2 = AU / YEAR**2


class System:
    """
    Prescribed star/planet system.

    The star follows a prescribed circular path around the origin.
    Planets either:
      - remain fixed at their initial inertial-frame positions, or
      - orbit the moving star on circular paths.

    The star's motion is prescribed, not solved using an N-body model.
    """

    def __init__(
        self,
        star_mass=1.0,          # Solar masses
        rA=3.0,                 # AU, planet A orbital radius relative to star
        rB=6.0,                 # AU, planet B orbital radius relative to star
        phaseA=0.0,             # radians
        phaseB=3.14,            # radians
        thrust=0.0098,          # m/s^2

        # Set False to keep the planet fixed in inertial coordinates
        move_planet_A=False,
        move_planet_B=False,

        # Prescribed circular motion of the star
        star_orbit_radius=0.05, # AU
        star_orbit_period=0.1,  # years
        star_phase=0.0,         # radians
        star_orbit_direction=-1  # -1 = counterclockwise, +1 = clockwise
    ):

        self.star_mass = star_mass
        self.mu = 4 * np.pi**2 * star_mass  # AU^3/year^2

        self.rA = rA
        self.rB = rB
        self.phaseA = phaseA
        self.phaseB = phaseB

        self.a = thrust / AU_YEAR2_TO_MS2  # AU/year^2

        self.move_planet_A = move_planet_A
        self.move_planet_B = move_planet_B

        self.star_orbit_radius = star_orbit_radius
        self.star_orbit_period = star_orbit_period
        self.star_phase = star_phase
        
        self.w_star = star_orbit_direction * 2 * np.pi / star_orbit_period
        
        self.star_orbit_direction = star_orbit_direction
        
        if star_orbit_direction not in (-1, 1):
            raise ValueError("star_orbit_direction must be +1 or -1")
        
        
        
        if star_orbit_period <= 0:
            raise ValueError("star_orbit_period must be positive.")
        if star_orbit_radius < 0:
            raise ValueError("star_orbit_radius cannot be negative.")
        if self.a <= 0:
            raise ValueError("thrust must be positive.")

        # Planet orbital angular velocities relative to the star.
        self.wA = np.sqrt(self.mu / self.rA**3)
        self.wB = np.sqrt(self.mu / self.rB**3)

        self.periodA = 2 * np.pi / self.wA
        self.periodB = 2 * np.pi / self.wB

        # Fixed planets are anchored at their initial positions relative
        # to the star's initial location.
        self.star_initial_position = self.star(0.0)[0]

    def star(self, t):
    
        angle = self.star_phase + self.w_star * t
    
        position = self.star_orbit_radius * np.array([
            np.cos(angle),
            np.sin(angle)
        ])
    
        velocity = self.star_orbit_radius * self.w_star * np.array([
            -np.sin(angle),
             np.cos(angle)
        ])
    
        acceleration = -self.w_star**2 * position
    
        return position, velocity, acceleration

    def planet_state(self, t, which):
        """
        Return planet position, velocity, and acceleration.

        All quantities are in the inertial coordinate frame:
          position: AU
          velocity: AU/year
          acceleration: AU/year^2
        """

        if which == "A":
            r, w, phase = self.rA, self.wA, self.phaseA
            moving = self.move_planet_A
        elif which == "B":
            r, w, phase = self.rB, self.wB, self.phaseB
            moving = self.move_planet_B
        else:
            raise ValueError("which must be 'A' or 'B'.")

        relative_initial_position = r * np.array([
            np.cos(phase),
            np.sin(phase)
        ])

        # A stationary planet remains at its initial inertial position.
        if not moving:
            position = self.star_initial_position + relative_initial_position
            return position, np.zeros(2), np.zeros(2)

        angle = phase + w * t

        relative_position = r * np.array([
            np.cos(angle),
            np.sin(angle)
        ])
        
        relative_velocity = r * w * np.array([
            -np.sin(angle),
             np.cos(angle)
        ])
        
        relative_acceleration = -w**2 * relative_position
        
        return (
            self.star_initial_position + relative_position,
            relative_velocity,
            relative_acceleration
        )

    def planet(self, t, which):
        """Compatibility wrapper returning planet position and velocity."""
        position, velocity, _ = self.planet_state(t, which)
        return position, velocity

    def print_parameters(self):
        print("\n--- System Parameters ---")
        print(f"Star mass:              {self.star_mass:.6f} solar masses")
        print(f"Planet A radius:        {self.rA:.6f} AU")
        print(f"Planet B radius:        {self.rB:.6f} AU")
        print(f"Planet A moving:        {self.move_planet_A}")
        print(f"Planet B moving:        {self.move_planet_B}")
        print(f"Planet A period:        {self.periodA:.6f} years")
        print(f"Planet B period:        {self.periodB:.6f} years")
        print(f"Star orbit radius:      {self.star_orbit_radius:.6f} AU")
        print(f"Star orbit period:      {self.star_orbit_period:.6f} years")
        print(f"Star angular velocity:  {self.w_star:.6f} rad/year")
        print(f"Maximum thrust:         {self.a:.3f} AU/year^2")
        print("-------------------------\n")


# ============================================================
# 2. SPACECRAFT EQUATIONS OF MOTION
# ============================================================

def gravity_acceleration(position, star_position, mu):
    """Gravity acceleration on the spacecraft, in AU/year^2."""

    relative_position = position - star_position
    radius = np.linalg.norm(relative_position)

    if radius < 1e-10:
        raise FloatingPointError("Spacecraft reached the star position.")

    return -mu * relative_position / radius**3


def dynamics(state, theta, throttle, sys, t=0.0):
    """
    Spacecraft equations of motion.

    state = [x, y, vx, vy]
    t is physical time in years.
    """

    x, y, vx, vy = state

    star_position, _, _ = sys.star(t)

    acceleration_gravity = gravity_acceleration(
        np.array([x, y]),
        star_position,
        sys.mu
    )

    acceleration_thrust = throttle * sys.a * np.array([
        np.cos(theta),
        np.sin(theta)
    ])

    acceleration = acceleration_gravity + acceleration_thrust

    return np.array([
        vx,
        vy,
        acceleration[0],
        acceleration[1]
    ])


# ============================================================
# 3. GRAVITY DERIVATIVES
# ============================================================

def _grav_jac(relative_position, mu):
    """
    Derivative of gravitational acceleration with respect to
    spacecraft position relative to the star.
    """

    x, y = relative_position
    r = np.linalg.norm(relative_position)

    if r < 1e-10:
        raise FloatingPointError("Gravity Jacobian is singular at the star.")

    return mu * np.array([
        [3 * x * x / r**5 - 1 / r**3, 3 * x * y / r**5],
        [3 * x * y / r**5,            3 * y * y / r**5 - 1 / r**3]
    ])


# ============================================================
# 4. INITIAL GUESS
# ============================================================

def _initial_guess(sys, N, tau):
    """
    Construct a flip-and-burn initial guess.

    The controls are integrated using RK4 so the initial trajectory
    approximately satisfies the dynamic constraints.
    """

    mu_scaled = sys.mu * tau**2

    pA0, vA0 = sys.planet(0.0, "A")
    vA0_scaled = vA0 * tau

    def planetB_position_scaled_time(s):
        return sys.planet(tau * s, "B")[0]

    # Estimate a transfer time using a simple flip-and-burn estimate.
    T = 2.0
    for _ in range(40):
        displacement = planetB_position_scaled_time(T) - pA0
        distance = np.linalg.norm(displacement)
        T_new = max(1e-3, 2.0 * np.sqrt(distance))
        if abs(T_new - T) < 1e-8:
            break
        T = T_new

    direction = planetB_position_scaled_time(T) - pA0
    direction_norm = np.linalg.norm(direction)

    if direction_norm < 1e-12:
        direction = np.array([1.0, 0.0])
    else:
        direction /= direction_norm

    U = np.zeros((N, 2))
    U[:N // 2] = direction
    U[N // 2:] = -direction

    def f(s, state, control):
        position = state[:2]
        velocity = state[2:]

        star_position = sys.star(tau * s)[0]
        relative_position = position - star_position
        radius = np.linalg.norm(relative_position)

        grav = -mu_scaled * relative_position / radius**3

        return np.concatenate([velocity, grav + control])

    h = T / N
    X = np.zeros((N + 1, 4))
    X[0] = np.concatenate([pA0, vA0_scaled])

    for i in range(N):
        s = i * h

        # RK4 integration with the star evaluated at each stage time.
        k1 = f(s, X[i], U[i])
        k2 = f(s + h / 2, X[i] + h * k1 / 2, U[i])
        k3 = f(s + h / 2, X[i] + h * k2 / 2, U[i])
        k4 = f(s + h, X[i] + h * k3, U[i])

        X[i + 1] = X[i] + h / 6 * (k1 + 2*k2 + 2*k3 + k4)

    return X, U, T


# ============================================================
# 5. OPTIMAL CONTROL PROBLEM
# ============================================================

def optimize_orbit(
    sys,
    N=100,
    T_guess=None,             # Physical years
    max_iterations=2000
):
    """
    Minimize transfer time using direct collocation and SLSQP.

    The star's prescribed motion is included in:
      - the initial guess,
      - the collocation constraints,
      - the analytic constraint Jacobian,
      - the endpoint conditions.
    """

    # Scaled time: one scaled acceleration unit equals maximum thrust.
    tau = 1.0 / np.sqrt(sys.a)
    mu = sys.mu * tau**2

    pA0, vA0 = sys.planet(0.0, "A")
    vA0_scaled = vA0 * tau
    initial_state = np.concatenate([pA0, vA0_scaled])

    def planetB_scaled(s):
        p, v, a = sys.planet_state(tau * s, "B")
        return p, v * tau, a * tau**2

    X0, U0, T0 = _initial_guess(sys, N, tau)

    if T_guess is not None:
        T0 = T_guess / tau

    nX = 4 * (N + 1)
    nU = 2 * N
    z0 = np.concatenate([X0.ravel(), U0.ravel(), [T0]])

    def unpack(z):
        X = z[:nX].reshape(N + 1, 4)
        U = z[nX:nX + nU].reshape(N, 2)
        T = z[-1]
        return X, U, T

    def node_gravity(position, scaled_time):
        star_position = sys.star(tau * scaled_time)[0]
        relative_position = position - star_position
        return gravity_acceleration(position, star_position, mu), relative_position

    def constraints(z):
        X, U, T = unpack(z)
        h = T / N

        pB, vB, _ = planetB_scaled(T)

        defects = np.zeros((N, 4))

        for i in range(N):
            s0 = i * h
            s1 = (i + 1) * h

            star0 = sys.star(tau * s0)[0]
            star1 = sys.star(tau * s1)[0]

            q0 = X[i, :2] - star0
            q1 = X[i + 1, :2] - star1

            r0 = np.linalg.norm(q0)
            r1 = np.linalg.norm(q1)

            g0 = -mu * q0 / r0**3
            g1 = -mu * q1 / r1**3

            # Piecewise-constant control U[i] is used at both
            # ends of this trapezoidal integration interval.
            f0 = np.concatenate([X[i, 2:], g0 + U[i]])
            f1 = np.concatenate([X[i + 1, 2:], g1 + U[i]])

            defects[i] = X[i + 1] - X[i] - 0.5 * h * (f0 + f1)

        return np.concatenate([
            X[0] - initial_state,
            X[-1] - np.concatenate([pB, vB]),
            defects.ravel()
        ])

    def constraints_jac(z):
        X, U, T = unpack(z)
        h = T / N

        J = np.zeros((8 + 4 * N, len(z)))

        # Initial state constraint.
        J[0:4, 0:4] = np.eye(4)

        # Final state constraint.
        pB, vB, aB = planetB_scaled(T)
        J[4:8, 4 * N:4 * N + 4] = np.eye(4)
        J[4:8, -1] = -np.concatenate([
            tau * (vB / tau),
            tau**2 * (aB / tau**2)
        ])

        # Evaluate gravity and its position Jacobian at each node.
        gravity = np.zeros((N + 1, 2))
        relative_positions = np.zeros((N + 1, 2))
        gravity_jacobians = np.zeros((N + 1, 2, 2))
        star_velocities = np.zeros((N + 1, 2))

        for i in range(N + 1):
            s = i * h
            star_pos, star_vel, _ = sys.star(tau * s)

            relative_positions[i] = X[i, :2] - star_pos
            radius = np.linalg.norm(relative_positions[i])

            gravity[i] = -mu * relative_positions[i] / radius**3
            gravity_jacobians[i] = _grav_jac(relative_positions[i], mu)
            star_velocities[i] = star_vel

        I4 = np.eye(4)

        for i in range(N):
            row = 8 + 4 * i

            F0 = np.zeros((4, 4))
            F1 = np.zeros((4, 4))

            F0[:2, 2:] = np.eye(2)
            F1[:2, 2:] = np.eye(2)

            F0[2:, :2] = gravity_jacobians[i]
            F1[2:, :2] = gravity_jacobians[i + 1]

            # Derivatives with respect to adjacent state nodes.
            J[row:row + 4, 4 * i:4 * i + 4] = -I4 - 0.5 * h * F0
            J[row:row + 4, 4 * (i + 1):4 * (i + 1) + 4] = I4 - 0.5 * h * F1

            # Each interval's control affects both trapezoid endpoints.
            J[row + 2, nX + 2 * i] = -h
            J[row + 3, nX + 2 * i + 1] = -h

            f0 = np.concatenate([X[i, 2:], gravity[i] + U[i]])
            f1 = np.concatenate([X[i + 1, 2:], gravity[i + 1] + U[i]])

            # Direct derivative from h = T/N.
            d_defect_dT = -0.5 / N * (f0 + f1)

            # The star's position at node i depends on T because
            # physical node time is tau * T * i/N.
            # This is the part that would be easy to overlook.
            ds_dt = i / N
            ds1_dt = (i + 1) / N

            dstar0_dT = tau * ds_dt * star_velocities[i]
            dstar1_dT = tau * ds1_dt * star_velocities[i + 1]

            dg0_dT = gravity_jacobians[i] @ (-dstar0_dT)
            dg1_dT = gravity_jacobians[i + 1] @ (-dstar1_dT)

            d_defect_dT[2:] -= 0.5 * h * (dg0_dT + dg1_dT)

            J[row:row + 4, -1] = d_defect_dT

        return J

    # Thrust magnitude constraint: |U_i| <= 1.
    def thrust_limit(z):
        _, U, _ = unpack(z)
        return 1.0 - np.sum(U**2, axis=1)

    def thrust_limit_jac(z):
        _, U, _ = unpack(z)

        J = np.zeros((N, len(z)))
        i = np.arange(N)

        J[i, nX + 2 * i] = -2 * U[:, 0]
        J[i, nX + 2 * i + 1] = -2 * U[:, 1]

        return J

    grad = np.zeros(len(z0))
    grad[-1] = 1.0

    bounds = [(None, None)] * (nX + nU) + [(1e-5, None)]

    print("\nStarting optimization...")
    print(f"Number of intervals: {N}")
    print(f"Initial scaled time guess: {T0:.6f}")
    print(f"Initial physical time guess: {T0 * tau:.8f} years")

    with tqdm(total=max_iterations, desc="Optimizing orbit",
              unit="iteration") as pbar:

        def callback(z):
            _, Uc, Tc = unpack(z)
            pbar.update(1)
            pbar.set_postfix({
                "Time (yr)": f"{Tc * tau:.8f}",
                "Throttle avg": f"{np.mean(np.linalg.norm(Uc, axis=1)):.3f}",
                "Error": f"{np.max(np.abs(constraints(z))):.1e}"
            })

        result = minimize(
            lambda z: z[-1],
            z0,
            jac=lambda z: grad,
            method="SLSQP",
            bounds=bounds,
            constraints=[
                {
                    "type": "eq",
                    "fun": constraints,
                    "jac": constraints_jac
                },
                {
                    "type": "ineq",
                    "fun": thrust_limit,
                    "jac": thrust_limit_jac
                }
            ],
            callback=callback,
            options={
                "maxiter": max_iterations,
                "ftol": 1e-9,
                "disp": True
            }
        )

    print("\nOptimization finished!")
    print("Success:", result.success)
    print("Message:", result.message)
    print("Iterations:", result.nit)
    print("Function evaluations:", result.nfev)
    print("Final constraint error (scaled units):",
          np.max(np.abs(constraints(result.x))))

    X, U, T = unpack(result.x)

    X_phys = X.copy()
    X_phys[:, 2:] /= tau

    throttle = np.linalg.norm(U, axis=1)
    theta = np.arctan2(U[:, 1], U[:, 0])

    return result, X_phys, theta, throttle, T * tau











def calculate_mission_metrics(sys, X, theta, throttle, T):
    """
    Calculate propulsion usage and mechanical energy exchange.

    Specific energies are reported in J/kg.
    Velocities are converted to m/s.
    """

    N = len(throttle)
    dt = T / N

    # Midpoint spacecraft states for each control interval.
    position = 0.5 * (X[:-1, :2] + X[1:, :2])
    velocity = 0.5 * (X[:-1, 2:] + X[1:, 2:])

    times = (np.arange(N) + 0.5) * dt

    # Thrust acceleration in AU/year^2.
    thrust_acc = sys.a * throttle[:, None] * np.column_stack([
        np.cos(theta),
        np.sin(theta)
    ])

    # Star state at each interval midpoint.
    star_states = [sys.star(t) for t in times]
    star_position = np.array([s[0] for s in star_states])
    star_velocity = np.array([s[1] for s in star_states])

    relative_position = position - star_position

    radius = np.linalg.norm(relative_position, axis=1)

    # --------------------------------------------------
    # 1. PROPULSION
    # --------------------------------------------------

    # Total accumulated delta-v.
    delta_v_used = np.sum(
        np.linalg.norm(thrust_acc, axis=1) * dt
    )

    # Net vector delta-v from thrust.
    net_delta_v = np.sum(thrust_acc, axis=0) * dt

    # Total time at nonzero throttle.
    thrust_time = np.sum(throttle > 1e-6) * dt

    # --------------------------------------------------
    # 2. ENERGY FROM THRUST
    # --------------------------------------------------

    thrust_power_specific = np.sum(
        velocity * thrust_acc, axis=1
    )

    thrust_work = np.sum(thrust_power_specific) * dt

    # --------------------------------------------------
    # 3. ENERGY FROM STAR MOTION
    # --------------------------------------------------

    star_energy_rate = (
        -sys.mu
        * np.sum(relative_position * star_velocity, axis=1)
        / radius**3
    )

    star_work = np.sum(star_energy_rate) * dt

    # --------------------------------------------------
    # 4. INITIAL AND FINAL MECHANICAL ENERGY
    # --------------------------------------------------

    def specific_energy(state, t):
        pos = state[:2]
        vel = state[2:]

        star_pos = sys.star(t)[0]
        r = np.linalg.norm(pos - star_pos)

        return 0.5 * np.dot(vel, vel) - sys.mu / r

    energy_initial = specific_energy(X[0], 0.0)
    energy_final = specific_energy(X[-1], T)

    energy_change = energy_final - energy_initial

    # --------------------------------------------------
    # 5. UNIT CONVERSIONS
    # --------------------------------------------------

    velocity_conversion = AU / YEAR
    energy_conversion = velocity_conversion**2

    print("\n========== MISSION METRICS ==========")

    print("\n--- Propulsion ---")
    print(f"Accumulated delta-v: {delta_v_used * velocity_conversion:.4f} m/s")
    print(f"Net thrust delta-v:  {np.linalg.norm(net_delta_v) * velocity_conversion:.4f} m/s")
    print(f"Thrusting time:      {thrust_time * 365.25:.4f} days")
    print(f"Average throttle:    {np.mean(throttle):.4f}")

    print("\n--- Energy Accounting ---")
    print(f"Initial specific energy: {energy_initial * energy_conversion:.6e} J/kg")
    print(f"Final specific energy:   {energy_final * energy_conversion:.6e} J/kg")
    print(f"Total energy change:     {energy_change * energy_conversion:.6e} J/kg")

    print(f"Energy from thrust:      {thrust_work * energy_conversion:.6e} J/kg")
    print(f"Energy from star motion: {star_work * energy_conversion:.6e} J/kg")

    print(f"Energy accounting error: {(energy_change - thrust_work - star_work) * energy_conversion:.6e} J/kg")

    print("=====================================")

    return {
        "delta_v_used": delta_v_used * velocity_conversion,
        "net_delta_v": net_delta_v * velocity_conversion,
        "thrust_time": thrust_time * YEAR,
        "thrust_work": thrust_work * energy_conversion,
        "star_work": star_work * energy_conversion,
        "initial_energy": energy_initial * energy_conversion,
        "final_energy": energy_final * energy_conversion,
        "energy_change": energy_change * energy_conversion,
    }













# ============================================================
# 6. VISUALIZATION
# ============================================================

def plot_solution(sys, X, theta, throttle, T):

    N = len(theta)
    times = np.linspace(0.0, T, N + 1)

    t_orbit = np.linspace(0.0, T, 500)

    A = np.array([sys.planet(t, "A")[0] for t in t_orbit])
    B = np.array([sys.planet(t, "B")[0] for t in t_orbit])
    S = np.array([sys.star(t)[0] for t in t_orbit])

    A_pos = np.array([sys.planet(t, "A")[0] for t in times])
    A_vel = np.array([sys.planet(t, "A")[1] for t in times])

    B_pos = np.array([sys.planet(t, "B")[0] for t in times])
    B_vel = np.array([sys.planet(t, "B")[1] for t in times])

    star_pos = np.array([sys.star(t)[0] for t in times])

    acc = np.array([
        dynamics(X[i], theta[i], throttle[i], sys, times[i])[2:]
        for i in range(N)
    ])

    gravity = np.array([
        gravity_acceleration(
            X[i, :2],
            sys.star(times[i])[0],
            sys.mu
        )
        for i in range(N)
    ])

    thrust_acc = np.column_stack([
        sys.a * throttle * np.cos(theta),
        sys.a * throttle * np.sin(theta)
    ])

    distance = np.linalg.norm(X[:, :2] - B_pos, axis=1)
    relative_velocity = np.linalg.norm(X[:, 2:] - B_vel, axis=1)

    # --------------------------------------------------------
    # FIGURE 1: ORBITAL VIEW
    # --------------------------------------------------------

    '''
    fig, ax = plt.subplots(figsize=(10, 10))

    ax.plot(S[:, 0], S[:, 1], "--", color="orange",
            alpha=0.7, label="Star trajectory")

    ax.scatter(*sys.star(0.0)[0], color="orange", s=250,
               label="Star initial position", zorder=5)

    ax.plot(A[:, 0], A[:, 1], "--", label="Planet A path")
    ax.plot(B[:, 0], B[:, 1], "--", label="Planet B path")

    ax.plot(X[:, 0], X[:, 1], color="red", linewidth=2.5,
            label="Spacecraft trajectory")

    ax.scatter(*A_pos[0], color="blue", s=100,
               label="Planet A departure", zorder=5)

    ax.scatter(*B_pos[0], color="green", s=100,
               label="Planet B initial", zorder=5)

    ax.scatter(*B_pos[-1], color="green", marker="*", s=250,
               label="Planet B arrival", zorder=5)

    ax.scatter(*X[0, :2], color="red", s=80, zorder=6)
    ax.scatter(*X[-1, :2], color="red", marker="*", s=200, zorder=6)

    # Thrust arrows: arrow length represents throttle.
    skip = max(1, N // 25)

    for i in range(0, N, skip):
        ax.arrow(
            X[i, 0], X[i, 1],
            0.08 * throttle[i] * np.cos(theta[i]),
            0.08 * throttle[i] * np.sin(theta[i]),
            head_width=0.025,
            color="black",
            alpha=0.7,
            length_includes_head=True
        )

    ax.set_aspect("equal")
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.set_title(f"Orbital Transfer: T = {T:.6f} years")
    ax.legend()
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.grid()
    '''
    
    
    fig, ax = plt.subplots(figsize=(10, 10))

    # Plot the complete orbital paths.
    ax.plot(S[:, 0], S[:, 1], "--", color="orange",
            alpha=0.7, label="Star trajectory")

    ax.plot(A[:, 0], A[:, 1], "--",
            label="Planet A path", alpha=0.5)

    ax.plot(B[:, 0], B[:, 1], "--",
            label="Planet B path", alpha=0.5)

    # Initial and final positions.
    ax.scatter(*A_pos[0], color="blue", s=100,
               label="Planet A departure", zorder=5)

    ax.scatter(*B_pos[0], color="green", s=100,
               label="Planet B initial", zorder=5)

    ax.scatter(*B_pos[-1], color="green",
               marker="*", s=250,
               label="Planet B arrival", zorder=5)

    ax.scatter(*X[0, :2], color="red", s=80,
               zorder=6, label="Spacecraft departure")

    ax.scatter(*X[-1, :2], color="red",
               marker="*", s=200,
               zorder=6, label="Spacecraft arrival")

    # --------------------------------------------------------
    # ANIMATED OBJECTS
    # --------------------------------------------------------

    # Star.
    star_point, = ax.plot(
        [], [], "o",
        color="orange",
        markersize=12,
        zorder=10,
        label="Star"
    )

    # Planet A.
    planet_A_point, = ax.plot(
        [], [], "o",
        color="blue",
        markersize=8,
        zorder=10,
        label="Planet A"
    )

    # Planet B.
    planet_B_point, = ax.plot(
        [], [], "o",
        color="green",
        markersize=8,
        zorder=10,
        label="Planet B"
    )

    # Spacecraft.
    spacecraft_point, = ax.plot(
        [], [], "o",
        color="red",
        markersize=6,
        zorder=12,
        label="Spacecraft"
    )

    # Progressively drawn spacecraft trajectory.
    trajectory_line, = ax.plot(
        [], [],
        color="red",
        linewidth=2.5,
        zorder=8
    )

    # Current thrust vector.
    thrust_arrow = ax.quiver(
        [X[0, 0]], [X[0, 1]],
        [0], [0],
        color="black",
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.004,
        zorder=11
    )

    # --------------------------------------------------------
    # AXIS CONFIGURATION
    # --------------------------------------------------------

    ax.set_aspect("equal")
    ax.set_xlabel("x (AU)")
    ax.set_ylabel("y (AU)")
    ax.set_title(f"Orbital Transfer: T = {T:.6f} years")

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)

    ax.legend(loc="upper right")
    ax.grid()

    plt.tight_layout()

    # --------------------------------------------------------
    # ANIMATION FUNCTIONS
    # --------------------------------------------------------

    orbit_animation = None

    if MAKE_ORBIT_ANIMATION:

        # Generate animation frame indices.
        frame_indices = np.arange(
            0, N + 1, ANIMATION_STEP_SIZE
        )

        # Ensure the final spacecraft position is included.
        if frame_indices[-1] != N:
            frame_indices = np.append(frame_indices, N)

        num_frames = len(frame_indices)

        frame_interval = 1000 / ANIMATION_FPS

        def init_animation():

            star_point.set_data([], [])
            planet_A_point.set_data([], [])
            planet_B_point.set_data([], [])
            spacecraft_point.set_data([], [])

            trajectory_line.set_data([], [])

            thrust_arrow.set_offsets([[X[0, 0], X[0, 1]]])
            thrust_arrow.set_UVC([0], [0])

            return (
                star_point,
                planet_A_point,
                planet_B_point,
                spacecraft_point,
                trajectory_line,
                thrust_arrow
            )

        def update_animation(frame):

            i = frame_indices[frame]

            # --------------------------------------------
            # Update star position.
            # --------------------------------------------

            star_point.set_data(
                [star_pos[i, 0]],
                [star_pos[i, 1]]
            )

            # --------------------------------------------
            # Update planet positions.
            # --------------------------------------------

            planet_A_point.set_data(
                [A_pos[i, 0]],
                [A_pos[i, 1]]
            )

            planet_B_point.set_data(
                [B_pos[i, 0]],
                [B_pos[i, 1]]
            )

            # --------------------------------------------
            # Update spacecraft position.
            # --------------------------------------------

            spacecraft_point.set_data(
                [X[i, 0]],
                [X[i, 1]]
            )

            # Progressively draw spacecraft trajectory.
            trajectory_line.set_data(
                X[:i + 1, 0],
                X[:i + 1, 1]
            )

            # --------------------------------------------
            # Update thrust vector.
            # --------------------------------------------

            # The final state has no corresponding control interval.
            control_index = min(i, N - 1)

            dx = (
                0.08 * throttle[control_index]
                * np.cos(theta[control_index])
            )

            dy = (
                0.08 * throttle[control_index]
                * np.sin(theta[control_index])
            )

            thrust_arrow.set_offsets(
                [[X[i, 0], X[i, 1]]]
            )

            thrust_arrow.set_UVC([dx], [dy])

            return (
                star_point,
                planet_A_point,
                planet_B_point,
                spacecraft_point,
                trajectory_line,
                thrust_arrow
            )

        # --------------------------------------------
        # Create animation.
        # --------------------------------------------

        orbit_animation = animation.FuncAnimation(
            fig,
            update_animation,
            init_func=init_animation,
            frames=num_frames,
            interval=frame_interval,
            blit=True,
            repeat=REPEAT_ANIMATION,
            repeat_delay=ANIMATION_LOOP_DELAY
        )

        # --------------------------------------------
        # Export animation.
        # --------------------------------------------

        if SAVE_ORBIT_ANIMATION:

            import os

            os.makedirs(
                os.path.dirname(ANIMATION_SAVE_PATH) or ".",
                exist_ok=True
            )

            print("\nSaving orbital animation...")

            orbit_animation.save(
                ANIMATION_SAVE_PATH,
                writer="pillow",
                fps=ANIMATION_FPS
            )

            print("Animation saved to:", ANIMATION_SAVE_PATH)

    else:

        # If animation is disabled, display the full trajectory.
        trajectory_line.set_data(X[:, 0], X[:, 1])
        trajectory_line.set_label("Spacecraft trajectory")

        ax.legend()

    
    
    
    plt.tight_layout()

    # --------------------------------------------------------
    # FIGURE 2: POSITION
    # --------------------------------------------------------

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax[0].plot(times, X[:, 0], label="Spacecraft x")
    ax[0].plot(times, A_pos[:, 0], "--", label="Planet A x")
    ax[0].plot(times, B_pos[:, 0], "--", label="Planet B x")
    ax[0].plot(times, star_pos[:, 0], ":", label="Star x")
    ax[0].set_ylabel("x (AU)")
    ax[0].legend()
    ax[0].grid()

    ax[1].plot(times, X[:, 1], label="Spacecraft y")
    ax[1].plot(times, A_pos[:, 1], "--", label="Planet A y")
    ax[1].plot(times, B_pos[:, 1], "--", label="Planet B y")
    ax[1].plot(times, star_pos[:, 1], ":", label="Star y")
    ax[1].set_ylabel("y (AU)")
    ax[1].set_xlabel("Time (years)")
    ax[1].legend()
    ax[1].grid()

    fig.suptitle("Position vs Time")
    plt.tight_layout()

    # --------------------------------------------------------
    # FIGURE 3: VELOCITY
    # --------------------------------------------------------

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax[0].plot(times, X[:, 2], label="Spacecraft vx")
    ax[0].plot(times, A_vel[:, 0], "--", label="Planet A vx")
    ax[0].plot(times, B_vel[:, 0], "--", label="Planet B vx")
    ax[0].set_ylabel("vx (AU/year)")
    ax[0].legend()
    ax[0].grid()

    ax[1].plot(times, X[:, 3], label="Spacecraft vy")
    ax[1].plot(times, A_vel[:, 1], "--", label="Planet A vy")
    ax[1].plot(times, B_vel[:, 1], "--", label="Planet B vy")
    ax[1].set_ylabel("vy (AU/year)")
    ax[1].set_xlabel("Time (years)")
    ax[1].legend()
    ax[1].grid()

    fig.suptitle("Velocity vs Time")
    plt.tight_layout()

    # --------------------------------------------------------
    # FIGURE 4: ACCELERATION
    # --------------------------------------------------------

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax[0].plot(times[:-1], gravity[:, 0], label="Gravity ax")
    ax[0].plot(times[:-1], thrust_acc[:, 0], label="Thrust ax")
    ax[0].plot(times[:-1], acc[:, 0], "--", label="Total ax")
    ax[0].set_ylabel("ax (AU/year²)")
    ax[0].legend()
    ax[0].grid()

    ax[1].plot(times[:-1], gravity[:, 1], label="Gravity ay")
    ax[1].plot(times[:-1], thrust_acc[:, 1], label="Thrust ay")
    ax[1].plot(times[:-1], acc[:, 1], "--", label="Total ay")
    ax[1].set_ylabel("ay (AU/year²)")
    ax[1].set_xlabel("Time (years)")
    ax[1].legend()
    ax[1].grid()

    fig.suptitle("Acceleration vs Time")
    plt.tight_layout()

    # --------------------------------------------------------
    # FIGURE 5: THRUST DIRECTION
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.step(times[:-1], np.unwrap(theta), where="post")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Thrust angle (rad)")
    ax.set_title("Thrust Direction vs Time")
    ax.grid()

    # --------------------------------------------------------
    # FIGURE 6: THROTTLE
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.step(times[:-1], throttle, where="post")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Throttle")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Throttle vs Time")
    ax.grid()

    # --------------------------------------------------------
    # FIGURE 7: RENDEZVOUS ERRORS
    # --------------------------------------------------------

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax[0].plot(times, distance)
    ax[0].set_ylabel("Distance (AU)")
    ax[0].set_title("Distance to Planet B")
    ax[0].grid()

    ax[1].plot(times, relative_velocity)
    ax[1].set_ylabel("Relative speed (AU/year)")
    ax[1].set_xlabel("Time (years)")
    ax[1].set_title("Relative Velocity")
    ax[1].grid()

    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------
    # NUMERICAL SUMMARY
    # --------------------------------------------------------

    print("\n========== RESULTS ==========")
    print(f"Travel time: {T:.8f} years")
    print(f"Travel time: {T * 365.25:.3f} days")
    print(f"Final position error: {distance[-1]:.8e} AU")
    print(f"Final velocity error: {relative_velocity[-1]:.8e} AU/year")
    print(f"Maximum thrust: {sys.a:.8e} AU/year²")
    print(f"Average throttle: {np.mean(throttle):.6f}")
    print(f"Minimum throttle: {np.min(throttle):.6f}")
    print(f"Maximum throttle: {np.max(throttle):.6f}")
    print("=============================")


# ============================================================
# 7. RUN
# ============================================================

if __name__ == "__main__":

    system = System(
        star_mass=1.0,

        rA=1.0,
        rB=1.0,

        phaseA=0.0,
        phaseB=3.14,

        thrust=0.0098,

        # False keeps each planet fixed at its initial position.
        move_planet_A=True,
        move_planet_B=True,

        # The star moves on a small prescribed circular path.
        star_orbit_radius=0.05,
        star_orbit_period=0.1,
        star_phase=0.0,
        star_orbit_direction=-1  # -1 = counterclockwise, +1 = clockwise
    )

    system.print_parameters()

    result, X, theta, throttle, T = optimize_orbit(
        system,
        N=50,
        max_iterations=2000
    )

    print("\nOptimization success:", result.success)
    print("Message:", result.message)
    print("Travel time:", T, "years")
    print("Travel time:", T * 365.25, "days")

    _, target_velocity = system.planet(T, "B")

    velocity_error = np.linalg.norm(X[-1, 2:] - target_velocity)

    print("Final velocity error:", velocity_error, "AU/year")

    metrics = calculate_mission_metrics(
        system, X, theta, throttle, T
    )    

    # ============================================================
    # ORBITAL ANIMATION CONFIGURATION
    # ============================================================
    
    MAKE_ORBIT_ANIMATION = True
    SAVE_ORBIT_ANIMATION = True
    
    ANIMATION_DURATION = 20       # Total playback duration (seconds)
    ANIMATION_FPS = 30
    ANIMATION_STEP_SIZE = 1       # Number of simulation points skipped per frame
    
    REPEAT_ANIMATION = True
    ANIMATION_LOOP_DELAY = 100    # Delay before restarting (ms)
    
    ANIMATION_SAVE_PATH = "animations/OrbitalTrajectory.gif"

    plot_solution(system, X, theta, throttle, T)
