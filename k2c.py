import math
import numpy as np

#mean anomaly -> eccentric anomaly -> true anomaly
#use true anomaly + orbit size/shape to find radius
#radius + true anomaly
#        ↓
#2D orbital position
#        ↓
#orbital parameters
#        ↓
#2D orbital velocity
#last step is transform the flat vectors into a 3d space



# Step 1: Compute the satellite's mean anomaly at the desired time.
def mean_anomaly(M0, mu, a, t0=None, t=None):
    if t0 is None or t is None or t == t0:
        M = M0
    else:
        delta_t = t - t0
        mean_motion = math.sqrt(mu / (a ** 3))
        M = M0 + delta_t * mean_motion

    return M % (2.0 * math.pi)


# Step 2: Solve Kepler's Equation to find the eccentric anomaly.
def solve_kepler(M, e, tolerance=1e-12, max_iterations=100):
    E = M

    for _ in range(max_iterations):
        f_E = E - e * math.sin(E) - M
        f_prime_E = 1.0 - e * math.cos(E)
        E_new = E - f_E / f_prime_E

        if abs(E_new - E) < tolerance:
            return E_new

        E = E_new

    raise RuntimeError(
        f"Kepler's Equation failed to converge after {max_iterations} "
        f"iterations (M={M}, e={e})."
    )


# Step 3: Convert eccentric anomaly into true anomaly.
def true_anomaly(E, e):
    y = math.sqrt(1.0 + e) * math.sin(E / 2.0)
    x = math.sqrt(1.0 - e) * math.cos(E / 2.0)
    return 2.0 * math.atan2(y, x)


# Step 4: Compute the current distance from the central body.
def orbital_radius(a, e, E):
    return a * (1.0 - e * math.cos(E))


# Step 5: Compute position and velocity within the orbital plane.
def orbital_frame_vectors(a, e, E, nu, rc, mu):
    orbital_position = np.array([
        rc * math.cos(nu),
        rc * math.sin(nu),
        0.0,
    ])

    velocity_scale = math.sqrt(mu * a) / rc
    orbital_velocity = np.array([
        velocity_scale * (-math.sin(E)),
        velocity_scale * (math.sqrt(1.0 - e ** 2) * math.cos(E)),
        0.0,
    ])

    return orbital_position, orbital_velocity


# Step 6: Rotate orbital-plane vectors into the inertial Cartesian frame.
def inertial_vectors(orbital_position, orbital_velocity, i, Omega, omega):
    cos_Omega = math.cos(Omega)
    sin_Omega = math.sin(Omega)
    cos_omega = math.cos(omega)
    sin_omega = math.sin(omega)
    cos_i = math.cos(i)
    sin_i = math.sin(i)

    transformation_matrix = np.array([
        [
            cos_omega * cos_Omega - sin_omega * cos_i * sin_Omega,
            -(sin_omega * cos_Omega + cos_omega * cos_i * sin_Omega),
            0.0,
        ],
        [
            cos_omega * sin_Omega + sin_omega * cos_i * cos_Omega,
            cos_omega * cos_i * cos_Omega - sin_omega * sin_Omega,
            0.0,
        ],
        [
            sin_omega * sin_i,
            cos_omega * sin_i,
            0.0,
        ],
    ])

    position_vector = transformation_matrix @ orbital_position
    velocity_vector = transformation_matrix @ orbital_velocity

    return position_vector, velocity_vector


# Main pipeline: Convert Keplerian elements into Cartesian state vectors.
def keplerian_to_cartesian(
    a,
    e,
    i,
    Omega,
    omega,
    M0,
    mu,
    t0=None,
    t=None,
    kepler_tolerance=1e-12,
    kepler_max_iterations=100,
):
    M = mean_anomaly(M0=M0, mu=mu, a=a, t0=t0, t=t)
    E = solve_kepler(
        M=M,
        e=e,
        tolerance=kepler_tolerance,
        max_iterations=kepler_max_iterations,
    )
    nu = true_anomaly(E=E, e=e)
    rc = orbital_radius(a=a, e=e, E=E)
    orbital_position, orbital_velocity = orbital_frame_vectors(
        a=a,
        e=e,
        E=E,
        nu=nu,
        rc=rc,
        mu=mu,
    )
    position_vector, velocity_vector = inertial_vectors(
        orbital_position=orbital_position,
        orbital_velocity=orbital_velocity,
        i=i,
        Omega=Omega,
        omega=omega,
    )

    return position_vector, velocity_vector


# Example test case used to verify the implementation.
if __name__ == "__main__":
    mu_earth = 3.986004418e14

    semi_major_axis = 7000000.0
    eccentricity = 0.001
    inclination = math.radians(45.0)
    longitude_of_ascending_node = math.radians(120.0)
    argument_of_periapsis = math.radians(60.0)
    mean_anomaly_at_epoch = math.radians(10.0)

    epoch_time = 0.0
    orbital_period = 2.0 * math.pi * math.sqrt(
        semi_major_axis ** 3 / mu_earth
    )
    evaluation_time = epoch_time + orbital_period / 2.0

    r_vec, v_vec = keplerian_to_cartesian(
        a=semi_major_axis,
        e=eccentricity,
        i=inclination,
        Omega=longitude_of_ascending_node,
        omega=argument_of_periapsis,
        M0=mean_anomaly_at_epoch,
        mu=mu_earth,
        t0=epoch_time,
        t=evaluation_time,
    )

    print("Position vector (m):", r_vec)
    print("Velocity vector (m/s):", v_vec)
    print("Position magnitude (m):", np.linalg.norm(r_vec))
    print("Velocity magnitude (m/s):", np.linalg.norm(v_vec))

    expected_position = np.array([
        5230942.04123594,
        250210.23518186,
        -4655233.81102528,
    ])

    expected_velocity = np.array([
        -1962.10190254,
        7046.55131405,
        -1824.04556462,
    ])

    assert np.allclose(r_vec, expected_position, atol=1e-5), "Position mismatch!"
    assert np.allclose(v_vec, expected_velocity, atol=1e-5), "Velocity mismatch!"
    print("All checks passed.")
