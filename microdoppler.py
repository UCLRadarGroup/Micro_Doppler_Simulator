"""
microdoppler.py: shared code for the drone radar workshop notebooks.

A simple point-scatterer model of a coherent radar sampled in slow time
(a CW radar, or a pulse radar at one range cell with a high PRF). Each target
is a set of point scatterers whose positions change with time. The baseband
return is

    s(t) = sum_k a_k * exp(j * phi_k) * exp(-j * 4*pi * r_k(t) / wavelength) + noise

where r_k(t) is the range from the radar (at the origin) to scatterer k and
phi_k is a fixed phase. Spectrograms (short-time Fourier transforms) of s(t)
show the micro-Doppler signature.

ILLUSTRATIVE teaching model: amplitudes, geometry and motion laws are
simplified, and scatterer amplitudes do not change with frequency or aspect.
Outputs are simulations, not measured data.

Conventions
-----------
* The radar is at the origin. Targets start at horizontal distance
  start_range_m along +x, at height altitude_m, and fly along -x towards the
  radar. Speeds in the config are APPROACH speeds: positive = towards the
  radar.
* Positive Doppler = closing (range decreasing): f_D = 2 * v_closing / lambda.
* Because targets are above the radar, the line-of-sight closing speed is
  the approach speed times cos(elevation angle).

Scatterer models
----------------
* Bodies (drone body, bird body, torso): one point each.
* Rotor blades: smooth, straight and specular, so each blade is a line of
  points with equal phase. The points are spaced at most a quarter
  wavelength apart; coarser spacing would create false flashes (grating
  lobes) when the line is tilted to the radar.
* Bird wings: rough, diffuse surfaces, so each point has a fixed random
  phase. The total power of a wing does not depend on how many points are
  used.
* Human body: one point per segment (torso, head, thighs, shins, feet,
  upper arms, forearms, hands), as in Chen's human walking model.
"""

import copy
import warnings

import numpy as np
from scipy.constants import c as SPEED_OF_LIGHT_M_PER_S
from scipy.signal import stft

TARGET_NAMES = ("Drone (quadcopter)", "Bird (basic)", "Walking person")
COLORBAR_LABEL = "Power relative to panel peak (dB)"
SPEED_AXIS_LABEL = "Line-of-sight closing speed (m/s)"


def default_config():
    """All physical parameters in one place. Returns a fresh copy each call,
    so notebooks can change values without affecting each other."""
    return copy.deepcopy({
        "radar": {
            "carrier_freq_hz": 10e9,       # X-band
            "prf_hz": 20e3,                # slow-time sample rate
            "duration_s": 1.0,
            "snr_db": 20.0,                # per-sample SNR relative to the body point
            "seed": 1,                     # noise seed (combined with the target)
        },
        "drone": {
            "start_range_m": 100.0,        # horizontal distance from the radar
            "altitude_m": 30.0,
            "approach_speed_m_per_s": 3.0,
            "body_amplitude": 1.0,
            "arm_offset_m": 0.19,          # rotor hub distance from the centre
            "blade_length_m": 0.12,
            "blades_per_rotor": 2,
            "min_points_per_blade": 15,    # raised automatically to keep spacing <= lambda/4
            "blade_amplitude": 0.6,        # coherent amplitude of one whole blade
            "rotor_rate_hz": [98.0, 100.0, 102.0, 104.0],   # mean rate of each rotor
            # Flight control keeps adjusting each motor, so rotor speeds wander.
            # Set to 0 for perfectly constant rotors (straight HERM lines).
            "rotor_rate_variation_fraction": 0.02,
            "rotor_rate_correlation_s": 0.1,
            "rotor_seed": 3,
            # flight path: {"type": "straight"} (towards the radar),
            # "stop_and_go" or "orbit"; see body_path()
            "trajectory": {"type": "straight"},
        },
        "bird_basic": {
            # Wings span sideways (y) and flap up and down in the y-z plane,
            # with a plain sinusoidal stroke and no other behaviour.
            "start_range_m": 100.0,
            "altitude_m": 50.0,
            "approach_speed_m_per_s": 8.0,
            "body_amplitude": 1.0,
            "wing_length_m": 0.32,
            "points_per_wing": 15,
            "wing_amplitude": 0.3,         # rms amplitude of one whole wing (diffuse)
            "flap_rate_hz": 5.0,
            "flap_amplitude_deg": 40.0,
            "scatter_seed": 5,             # fixed random phases of wing points
        },
        "bird_advanced": {
            # Same flight geometry as the basic bird, plus the behaviours below.
            "start_range_m": 100.0,
            "altitude_m": 50.0,
            "approach_speed_m_per_s": 8.0,     # mean speed
            "speed_variation_fraction": 0.05,  # slow random speed changes (std)
            "body_amplitude": 1.0,
            "body_bob_m": 0.02,                # body rises on the downstroke
            # two-part wing: upper arm and forearm
            "upper_arm_length_m": 0.18,
            "forearm_length_m": 0.14,
            "points_per_segment": 8,
            "segment_amplitude": 0.21,         # rms amplitude per wing segment (diffuse)
            "upper_arm_flap_amplitude_deg": 35.0,
            "forearm_extra_amplitude_deg": 15.0,  # forearm swings further
            "forearm_phase_lag_deg": 30.0,        # forearm lags the upper arm
            "mean_wing_angle_deg": 5.0,           # dihedral, also the glide pose
            # asymmetric stroke and upstroke fold
            "downstroke_fraction": 0.6,        # share of each cycle spent going down
            "upstroke_sweep_deg": 40.0,        # forearm swept back on the upstroke
            # flap-glide flight
            "flap_rate_hz": 5.0,
            "flap_bout_s": [0.4, 1.0],         # min, max length of a flapping bout
            "glide_s": [0.3, 0.8],             # min, max length of a glide
            "ramp_s": 0.08,                    # time to start or stop flapping
            # beat-to-beat variation
            "rate_jitter_fraction": 0.08,      # std of flap-rate changes
            "amplitude_jitter_fraction": 0.1,  # std of flap-amplitude changes
            "jitter_correlation_s": 0.25,      # how quickly they wander
            "behaviour_seed": 7,               # flight behaviour and scatter phases
            "trajectory": {"type": "straight"},   # or "orbit"; see body_path()
        },
        "flock": {
            # N advanced birds, each a variation on the "bird_advanced" settings
            "n_birds": 5,
            "position_spread_m": 3.0,          # std of each bird's offset in x and height
            "speed_spread_fraction": 0.05,     # std of each bird's mean speed
            "flap_rate_spread_fraction": 0.1,  # std of each bird's flap rate
            "flock_seed": 11,
        },
        "person": {
            # Body segments as single point scatterers (as in Chen's human
            # model). Each foot stays on the ground during stance and swings
            # forward during swing; knees come from the hip and ankle
            # positions (two-link leg); arms swing opposite to the legs.
            "start_range_m": 100.0,
            "approach_speed_m_per_s": 1.4,     # mean walking speed
            "gait_rate_hz": 0.9,               # strides per second (2 steps per stride)
            "stance_fraction": 0.6,            # share of each stride a foot is on the ground
            "torso_speed_variation_fraction": 0.1,  # torso speeds up and slows twice per stride
            "torso_bob_m": 0.02,               # torso lowest when both feet are down
            "hip_height_m": 0.92,              # mean height of the hip joint
            "thigh_length_m": 0.5,
            "shin_length_m": 0.5,
            "ankle_height_m": 0.08,
            "foot_lift_m": 0.1,                # peak ankle lift during swing
            "shoulder_above_hip_m": 0.5,
            "upper_arm_length_m": 0.3,
            "forearm_length_m": 0.3,
            "arm_swing_deg": 25.0,
            "elbow_bend_deg": 20.0,
            # relative strengths of the segment echoes
            "amplitudes": {"torso": 1.0, "head": 0.3, "thigh": 0.35, "shin": 0.3,
                           "foot": 0.15, "upper_arm": 0.25, "forearm": 0.2, "hand": 0.1},
        },
        "rti": {
            # Range-time intensity (RTI) simulation: a stepped-frequency /
            # wideband X-band radar measuring one range profile per dwell.
            "bandwidth_hz": 150e6,             # range resolution c / 2B = 1 m
            "frequency_step_hz": 250e3,        # unambiguous range c / 2 step = 600 m
            "profile_rate_hz": 100.0,          # range profiles per second
            "duration_s": 10.0,
            # SNR of a 1 m^2 target at the reference range, per profile
            "reference_snr_db": 50.0,
            "reference_range_m": 100.0,
            "seed": 4,
            # stationary ground clutter: point scatterers spread along range,
            # each moving slightly (wind), so the clutter has a narrow Doppler
            # spread around 0 Hz
            "clutter": {
                "enabled": False,
                "range_m": [20.0, 290.0],
                "spacing_m": 1.5,
                "rcs_m2": 1.0,              # per scatterer (order of magnitude for land clutter)
                "wander_m": 0.001,          # rms random movement of each scatterer
                "wander_correlation_s": 0.2,
                "seed": 8,
            },
            # typical speeds and representative X-band RCS for each class
            # (orders of magnitude only: RCS changes a lot with aspect,
            # size and species)
            "targets": {
                "Drone (quadcopter)": {"start_range_m": 250.0, "approach_speed_m_per_s": 8.0,
                                       "rcs_m2": 0.02},     # about -17 dBsm
                "Bird (advanced)": {"start_range_m": 300.0, "approach_speed_m_per_s": 12.0,
                                    "rcs_m2": 0.003},       # about -25 dBsm, pigeon-sized
                "Walking person": {"start_range_m": 150.0, "approach_speed_m_per_s": 1.4,
                                   "rcs_m2": 1.0},          # about 0 dBsm
            },
        },
        "stft": {
            # fast blades need short windows, slow limbs need long ones
            # the drone default is a long window (HERM lines); use about 16
            # samples (0.8 ms) to see individual blade flashes instead
            "window_samples": {"Drone (quadcopter)": 4096,  # 205 ms at 20 kHz
                               "Bird (basic)": 1024,        # 51 ms
                               "Bird (advanced)": 1024,
                               "Bird flock": 1024,
                               "Walking person": 2048},     # 102 ms
            "overlap_fraction": 0.9,
            "dynamic_range_db": 50.0,
        },
    })


# --------------------------------------------------------------------------
# Basic radar relations
# --------------------------------------------------------------------------
def wavelength_m(carrier_freq_hz):
    return SPEED_OF_LIGHT_M_PER_S / carrier_freq_hz


def range_from_delay_m(delay_s):
    """Two-way travel: R = c * t / 2."""
    return SPEED_OF_LIGHT_M_PER_S * np.asarray(delay_s) / 2


def doppler_hz(closing_speed_m_per_s, carrier_freq_hz):
    """f_D = 2 v / lambda, with v > 0 meaning the range is decreasing."""
    return 2 * np.asarray(closing_speed_m_per_s) / wavelength_m(carrier_freq_hz)


def elevation_deg(start_range_m, altitude_m):
    return float(np.degrees(np.arctan2(altitude_m, start_range_m)))


def time_axis(radar):
    n = int(round(radar["duration_s"] * radar["prf_hz"]))
    if n < 2:
        raise ValueError(f"duration_s * prf_hz gives {n} samples; need at least 2")
    return np.arange(n) / radar["prf_hz"]


# --------------------------------------------------------------------------
# Random helpers
# --------------------------------------------------------------------------
def smooth_noise(t, correlation_s, rng):
    """Zero-mean random signal with standard deviation of about 1, wandering
    on a time scale of correlation_s (Gaussian knots, linearly interpolated;
    interpolation lowers the variance by 2/3 on average, so it is rescaled)."""
    n_knots = int(np.ceil((t[-1] - t[0]) / correlation_s)) + 2
    knots_t = t[0] + correlation_s * np.arange(n_knots)
    return np.interp(t, knots_t, rng.normal(size=n_knots)) / np.sqrt(2 / 3)


def spawn_rngs(seed, n):
    """n independent random generators from one seed. Each process (speed,
    flap rate, ...) gets its own stream, so changing one setting does not
    reshuffle the others."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def positive_factor(variation_fraction, noise, what):
    """1 + variation * noise, checked to stay positive."""
    factor = 1 + variation_fraction * noise
    if np.any(factor <= 0):
        raise ValueError(f"{what} variation is too large: the value changes sign")
    return factor


def integrate(rate, dt):
    """Running integral of a sampled rate, starting at 0."""
    return np.concatenate([[0.0], np.cumsum(rate[:-1]) * dt])


# --------------------------------------------------------------------------
# Targets: each returns ranges (n_scatterers, n_samples) and complex
# amplitudes (n_scatterers,)
# --------------------------------------------------------------------------
def point_ranges(t, start_range_m, approach_speed_m_per_s, amplitude):
    """A single point moving straight towards the radar at constant speed."""
    r = start_range_m - approach_speed_m_per_s * t
    return r[None, :], np.array([amplitude], dtype=complex)


def diffuse_amplitudes(n_points, total_rms_amplitude, rng):
    """Equal-magnitude points with fixed random phases: a rough surface.
    Total power is total_rms_amplitude**2 whatever the number of points."""
    phases = rng.uniform(0, 2 * np.pi, n_points)
    return total_rms_amplitude / np.sqrt(n_points) * np.exp(1j * phases)


def _smooth_step(t, start_s, duration_s):
    """0 before start_s, 1 after start_s + duration_s, raised-cosine between."""
    u = np.clip((t - start_s) / duration_s, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def body_path(t, p, speed):
    """Body position (x, y, z without bob) and horizontal unit direction of
    travel (fx, fy) for the trajectory in p["trajectory"].

    speed: path speed (m/s) at each sample, e.g. the approach speed with any
    random variation already applied.

    Trajectory types:
      straight     fly along -x, straight towards the radar
      stop_and_go  approach, slow to a hover, hover, then fly away:
                   decelerate_at_s, ramp_s, hover_s, retreat_speed_m_per_s
      orbit        circle a point at constant height: centre_range_m,
                   radius_m, start_angle_deg (0 = far side), clockwise
    """
    tr = p["trajectory"]
    dt = t[1] - t[0]
    z = np.full_like(t, p["altitude_m"])
    if tr["type"] == "straight":
        x = p["start_range_m"] - integrate(speed, dt)
        return x, np.zeros_like(t), z, -np.ones_like(t), np.zeros_like(t)
    if tr["type"] == "stop_and_go":
        t1 = tr["decelerate_at_s"]
        t2 = t1 + tr["ramp_s"] + tr["hover_s"]
        # signed speed towards the radar: + approaching, - flying away
        v = (speed * (1 - _smooth_step(t, t1, tr["ramp_s"]))
             - tr["retreat_speed_m_per_s"] * _smooth_step(t, t2, tr["ramp_s"]))
        x = p["start_range_m"] - integrate(v, dt)
        fx = np.where(t < t2, -1.0, 1.0)
        return x, np.zeros_like(t), z, fx, np.zeros_like(t)
    if tr["type"] == "orbit":
        sign = -1.0 if tr["clockwise"] else 1.0
        phi = np.deg2rad(tr["start_angle_deg"]) + sign * integrate(speed, dt) / tr["radius_m"]
        x = tr["centre_range_m"] + tr["radius_m"] * np.cos(phi)
        y = tr["radius_m"] * np.sin(phi)
        return x, y, z, -sign * np.sin(phi), sign * np.cos(phi)
    raise ValueError(f"unknown trajectory type {tr['type']!r}")


def drone_positions(t, p, lam_m):
    """Quadcopter: body point plus coherent point scatterers along each blade.

    Returns scatterer positions (n_scatterers, 3, n_samples) in metres
    (x towards the target from the radar, y sideways, z up) and amplitudes.
    Rotor discs are horizontal; hubs are spread evenly round the body and
    neighbouring rotors spin in opposite directions. Each rotor's rate wanders
    slightly about its mean (flight control), so HERM lines wobble rather
    than being perfectly straight.

    Blade flashes vs HERM lines (two views of the same signal):
      * A straight blade gives a strong, wide-band "flash" each time it is
        broadside (at right angles) to the radar line of sight. With N blades
        turning at f_rot rev/s there are N * f_rot flashes per second if N is
        even (opposite blades flash together) and 2 * N * f_rot if N is odd.
        A 2-blade rotor at 100 rev/s therefore flashes every 5 ms.
      * The flashes reach +/- 2 * v_tip * cos(elevation) / lambda either side
        of the body line, where v_tip = 2 * pi * f_rot * blade length.
      * Because the rotor looks the same after turning by 1/N of a
        revolution, the complex (I/Q) signal repeats N * f_rot times per
        second, so over a long observation its spectrum is a comb of lines
        (HERM: helicopter rotor modulation) spaced by N * f_rot, e.g. 200 Hz
        for 2 blades at 100 rev/s. For even N this equals the flash rate; for
        odd N it is half the flash rate, because alternate flashes come from
        the approaching and the receding side of the rotor.
      * Which one a spectrogram shows depends on its window: a window much
        shorter than the flash interval separates flashes in time; a window
        covering many revolutions separates HERM lines in frequency.
    """
    x_body, y_body, alt, _, _ = body_path(t, p, np.full_like(t, p["approach_speed_m_per_s"]))
    positions = [(x_body, y_body, alt)]
    amps = [complex(p["body_amplitude"])]

    # quarter-wavelength spacing (or finer) avoids false flashes
    n_pts = max(p["min_points_per_blade"], int(np.ceil(4 * p["blade_length_m"] / lam_m)))
    radii = (np.arange(n_pts) + 0.5) * p["blade_length_m"] / n_pts
    point_amp = p["blade_amplitude"] / n_pts

    n_rotors = len(p["rotor_rate_hz"])
    rngs = spawn_rngs(p["rotor_seed"], n_rotors)
    dt = t[1] - t[0]
    for k, mean_rate_hz in enumerate(p["rotor_rate_hz"]):
        hub_angle = np.pi / 4 + 2 * np.pi * k / n_rotors
        hub_x = p["arm_offset_m"] * np.cos(hub_angle)
        hub_y = p["arm_offset_m"] * np.sin(hub_angle)
        spin = 1 if k % 2 == 0 else -1
        rate_hz = mean_rate_hz * positive_factor(
            p["rotor_rate_variation_fraction"],
            smooth_noise(t, p["rotor_rate_correlation_s"], rngs[k]), "rotor rate")
        rotor_cycles = integrate(rate_hz, dt)
        for b in range(p["blades_per_rotor"]):
            angle = spin * 2 * np.pi * rotor_cycles + 2 * np.pi * b / p["blades_per_rotor"]
            for rad in radii:
                x = x_body + hub_x + rad * np.cos(angle)
                y = y_body + hub_y + rad * np.sin(angle)
                positions.append((x, y, alt))
                amps.append(point_amp)
    return np.array(positions), np.array(amps, dtype=complex)


def bird_basic_positions(t, p, lam_m):
    """Basic bird: flies straight at the radar, wings span sideways (y) and
    flap up and down in the y-z plane with a pure sinusoidal stroke.
    The radar looks up at the bird, so the vertical wing motion changes the
    range by about sin(elevation) times the wing's vertical speed."""
    rng = np.random.default_rng(p["scatter_seed"])
    x_body = p["start_range_m"] - p["approach_speed_m_per_s"] * t
    alt = p["altitude_m"]
    positions = [(x_body, np.zeros_like(t), np.full_like(t, alt))]
    amps = [complex(p["body_amplitude"])]
    flap = np.deg2rad(p["flap_amplitude_deg"]) * np.sin(2 * np.pi * p["flap_rate_hz"] * t)
    n = p["points_per_wing"]
    radii = (np.arange(n) + 0.5) * p["wing_length_m"] / n
    for side in (+1, -1):
        wing_amps = diffuse_amplitudes(n, p["wing_amplitude"], rng)
        for rad, a in zip(radii, wing_amps):
            y = side * rad * np.cos(flap)
            z = alt + rad * np.sin(flap)
            positions.append((x_body, y, z))
            amps.append(a)
    return np.array(positions), np.array(amps, dtype=complex)


def flap_glide_envelope(t, bout_s, glide_s, ramp_s, rng):
    """0 = gliding, 1 = full flapping. Starts part-way through a flapping
    bout, then alternates random bout and glide lengths. Transitions are
    smoothed over ramp_s and shaped with a raised cosine, so the wing speed
    changes smoothly (no artificial Doppler jumps)."""
    if not (0 < bout_s[0] <= bout_s[1] and 0 <= glide_s[0] <= glide_s[1] and ramp_s > 0):
        raise ValueError("need 0 < bout min <= bout max, 0 <= glide min <= glide max, ramp_s > 0")
    first = rng.uniform(*bout_s)
    now = t[0] - rng.uniform() * first
    edges, state, length = [], 1.0, first
    while now < t[-1]:
        edges.append((now, now + length, state))
        now += length
        state = 1.0 - state
        length = rng.uniform(*(bout_s if state == 1.0 else glide_s))
    target = np.zeros_like(t)
    for start, end, value in edges:
        target[(t >= start) & (t < end)] = value
    kernel = max(1, int(round(ramp_s / (t[1] - t[0]))))
    padded = np.pad(target, kernel, mode="edge")       # avoid edge roll-off
    linear = np.convolve(padded, np.ones(kernel) / kernel, mode="same")[kernel:-kernel]
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(linear, 0.0, 1.0))


def stroke_waveform(phase_cycles, downstroke_fraction):
    """Wing position over a cycle, +1 = top, -1 = bottom. The downstroke
    takes downstroke_fraction of the cycle, the upstroke the rest; position
    and speed are continuous at the joins. Also returns a smooth upstroke
    indicator (0 outside the upstroke, peaking at 1 mid-upstroke) used for
    folding the wing."""
    d = downstroke_fraction
    if not 0.0 < d < 1.0:
        raise ValueError("downstroke_fraction must be between 0 and 1")
    u = np.mod(phase_cycles, 1.0)
    down = u < d
    w = np.where(down, np.cos(np.pi * u / d), -np.cos(np.pi * (u - d) / (1 - d)))
    upstroke = np.where(down, 0.0, np.sin(np.pi * (u - d) / (1 - d)) ** 2)
    return w, upstroke


def bird_advanced_positions(t, p, lam_m):
    """Bird following p["trajectory"] (by default straight at the radar),
    wings spanning at right angles to its direction of travel and flapping
    up and down. Each wing = upper arm + forearm, with
    flap-glide flight, an asymmetric stroke, the forearm swept back (away
    from the radar) on the upstroke, a bobbing body and random variation."""
    rng_speed, rng_rate, rng_amp, rng_env, rng_scatter = spawn_rngs(p["behaviour_seed"], 5)
    dt = t[1] - t[0]

    speed = p["approach_speed_m_per_s"] * positive_factor(
        p["speed_variation_fraction"], smooth_noise(t, 1.0, rng_speed), "speed")
    if p["trajectory"]["type"] == "stop_and_go":
        raise ValueError("birds cannot hover: use a straight or orbit trajectory")
    x_body, y_body, z_path, fx, fy = body_path(t, p, speed)
    # wings span at right angles to the direction of travel; "back" is behind it
    span_x, span_y = fy, -fx
    back_x, back_y = -fx, -fy

    rate_hz = p["flap_rate_hz"] * positive_factor(
        p["rate_jitter_fraction"], smooth_noise(t, p["jitter_correlation_s"], rng_rate),
        "flap rate")
    phase_cycles = integrate(rate_hz, dt)
    amp_scale = positive_factor(
        p["amplitude_jitter_fraction"], smooth_noise(t, p["jitter_correlation_s"], rng_amp),
        "flap amplitude")
    env = flap_glide_envelope(t, p["flap_bout_s"], p["glide_s"], p["ramp_s"], rng_env)

    w_upper, upstroke = stroke_waveform(phase_cycles, p["downstroke_fraction"])
    w_fore, _ = stroke_waveform(phase_cycles - p["forearm_phase_lag_deg"] / 360.0,
                                p["downstroke_fraction"])
    mean = np.deg2rad(p["mean_wing_angle_deg"])
    a_up = np.deg2rad(p["upper_arm_flap_amplitude_deg"]) * amp_scale * env
    a_fore = np.deg2rad(p["upper_arm_flap_amplitude_deg"]
                        + p["forearm_extra_amplitude_deg"]) * amp_scale * env
    theta_upper = mean + a_up * w_upper
    theta_fore = mean + a_fore * w_fore
    sweep = np.deg2rad(p["upstroke_sweep_deg"]) * upstroke * env

    z_body = z_path - p["body_bob_m"] * env * w_upper   # up on the downstroke
    positions = [(x_body, y_body, z_body)]
    amps = [complex(p["body_amplitude"])]
    n = p["points_per_segment"]
    s_up = (np.arange(n) + 0.5) * p["upper_arm_length_m"] / n
    s_fore = (np.arange(n) + 0.5) * p["forearm_length_m"] / n
    for side in (+1, -1):
        wrist_out = side * p["upper_arm_length_m"] * np.cos(theta_upper)   # along the span
        wrist_z = p["upper_arm_length_m"] * np.sin(theta_upper)
        for s, a in zip(s_up, diffuse_amplitudes(n, p["segment_amplitude"], rng_scatter)):
            out = side * s * np.cos(theta_upper)
            positions.append((x_body + out * span_x, y_body + out * span_y,
                              z_body + s * np.sin(theta_upper)))
            amps.append(a)
        for s, a in zip(s_fore, diffuse_amplitudes(n, p["segment_amplitude"], rng_scatter)):
            out = wrist_out + side * s * np.cos(sweep) * np.cos(theta_fore)
            behind = s * np.sin(sweep)                  # forearm swept back
            positions.append((x_body + out * span_x + behind * back_x,
                              y_body + out * span_y + behind * back_y,
                              z_body + wrist_z + s * np.cos(sweep) * np.sin(theta_fore)))
            amps.append(a)
    return np.array(positions), np.array(amps, dtype=complex)


def ranges_from_positions(positions):
    """positions (n_scatterers, 3, n_samples) -> ranges from the radar at the origin."""
    if positions.ndim != 3 or positions.shape[1] != 3:
        raise ValueError("positions must be (n_scatterers, 3, n_samples)")
    return np.sqrt((positions**2).sum(axis=1))


def drone_ranges(t, p, lam_m):
    pos, amps = drone_positions(t, p, lam_m)
    return ranges_from_positions(pos), amps


def bird_basic_ranges(t, p, lam_m):
    pos, amps = bird_basic_positions(t, p, lam_m)
    return ranges_from_positions(pos), amps


def bird_advanced_ranges(t, p, lam_m):
    pos, amps = bird_advanced_positions(t, p, lam_m)
    return ranges_from_positions(pos), amps


def flock_ranges(t, cfg, lam_m):
    """A flock of advanced birds. Each bird gets its own offset in distance
    and height, mean speed, flap rate and behaviour seed, so the birds flap
    and glide out of step."""
    f, base = cfg["flock"], cfg["bird_advanced"]
    if f["n_birds"] < 1:
        raise ValueError("n_birds must be at least 1")
    rng = np.random.default_rng(f["flock_seed"])
    all_r, all_a = [], []
    for _ in range(f["n_birds"]):
        p = dict(base)
        p["start_range_m"] = base["start_range_m"] + f["position_spread_m"] * rng.normal()
        p["altitude_m"] = base["altitude_m"] + f["position_spread_m"] * rng.normal()
        p["approach_speed_m_per_s"] = base["approach_speed_m_per_s"] * (
            1 + f["speed_spread_fraction"] * rng.normal())
        p["flap_rate_hz"] = base["flap_rate_hz"] * (
            1 + f["flap_rate_spread_fraction"] * rng.normal())
        p["behaviour_seed"] = int(rng.integers(0, 2**31))
        r, a = bird_advanced_ranges(t, p, lam_m)
        all_r.append(r)
        all_a.append(a)
    return np.vstack(all_r), np.concatenate(all_a)


def _foot_advance(cycles, stride_m, stance_fraction):
    """Distance a foot has moved forward after `cycles` strides: still during
    stance, then forward by one stride during swing with a smooth (half
    cosine) speed profile."""
    n = np.floor(cycles)
    u = cycles - n
    s = np.clip((u - stance_fraction) / (1 - stance_fraction), 0.0, 1.0)
    return (n + 0.5 - 0.5 * np.cos(np.pi * s)) * stride_m, s


def _knee(hip_x, hip_z, ankle_x, ankle_z, thigh, shin):
    """Two-link leg: knee position from hip and ankle (law of cosines), knee
    bending forward (towards -x, the walking direction)."""
    dx, dz = ankle_x - hip_x, ankle_z - hip_z
    d = np.hypot(dx, dz)
    if np.any(d >= thigh + shin):
        raise ValueError(f"ankle out of reach of the hip (max distance {d.max():.3f} m, "
                         f"leg {thigh + shin:.3f} m): shorten the stride, lower the hip "
                         "or lengthen the leg")
    alpha = np.arccos(np.clip((thigh**2 + d**2 - shin**2) / (2 * thigh * d), -1, 1))
    ux, uz = dx / np.hypot(dx, dz), dz / np.hypot(dx, dz)
    # rotate the (downward) hip-to-ankle direction by alpha towards -x, so the
    # knee always bends forward; one fixed branch keeps the motion smooth
    kx = ux * np.cos(alpha) + uz * np.sin(alpha)
    kz = -ux * np.sin(alpha) + uz * np.cos(alpha)
    if np.any(uz >= 0):
        raise ValueError("ankle above hip: leg geometry is not valid")
    return hip_x + thigh * kx, hip_z + thigh * kz


def person_positions(t, p, lam_m):
    """Walking person, coming straight towards the radar. Returns positions
    (n_scatterers, 3, n_samples), amplitudes and segment names.

    Segments (one point each): torso, head, and for each side a thigh, shin,
    foot, upper arm, forearm and hand. The feet are fixed on the ground
    during stance (zero Doppler) and swing forward faster than the body; the
    arms swing opposite to the leg on the same side."""
    a = p["amplitudes"]
    v = p["approach_speed_m_per_s"]
    f = p["gait_rate_hz"]
    sf = p["stance_fraction"]
    if not 0 < sf < 1:
        raise ValueError("stance_fraction must be between 0 and 1")
    dt = t[1] - t[0]
    cycles = f * t
    speed = v * positive_factor(p["torso_speed_variation_fraction"],
                                np.cos(4 * np.pi * cycles), "torso speed")
    hip_x = p["start_range_m"] - integrate(speed, dt)
    hip_z = p["hip_height_m"] - p["torso_bob_m"] * np.cos(4 * np.pi * cycles)
    zero = np.zeros_like(t)
    names, positions, amps = [], [], []

    def add(name, x, z, amp):
        names.append(name)
        positions.append((x, zero, z))
        amps.append(complex(amp))

    add("torso", hip_x, hip_z + 0.25, a["torso"])
    add("head", hip_x, hip_z + p["shoulder_above_hip_m"] + 0.2, a["head"])
    stride = v / f
    for side, offset in (("right", 0.0), ("left", 0.5)):
        # foot placed under the hip at mid-stance
        advance, swing = _foot_advance(cycles + offset, stride, sf)
        ankle_x = p["start_range_m"] - stride * (sf / 2 - offset) - advance
        ankle_z = p["ankle_height_m"] + p["foot_lift_m"] * np.sin(np.pi * swing) ** 2
        knee_x, knee_z = _knee(hip_x, hip_z, ankle_x, ankle_z,
                               p["thigh_length_m"], p["shin_length_m"])
        add(f"{side} thigh", (hip_x + knee_x) / 2, (hip_z + knee_z) / 2, a["thigh"])
        add(f"{side} shin", (knee_x + ankle_x) / 2, (knee_z + ankle_z) / 2, a["shin"])
        add(f"{side} foot", ankle_x, ankle_z, a["foot"])
        # arm: back when the same-side foot lands (start of stance), forward half a stride later
        theta = -np.deg2rad(p["arm_swing_deg"]) * np.cos(2 * np.pi * (cycles + offset))
        sh_x, sh_z = hip_x, hip_z + p["shoulder_above_hip_m"]
        el_x = sh_x - p["upper_arm_length_m"] * np.sin(theta)       # forward = towards -x
        el_z = sh_z - p["upper_arm_length_m"] * np.cos(theta)
        fore = theta + np.deg2rad(p["elbow_bend_deg"])
        hand_x = el_x - p["forearm_length_m"] * np.sin(fore)
        hand_z = el_z - p["forearm_length_m"] * np.cos(fore)
        add(f"{side} upper arm", (sh_x + el_x) / 2, (sh_z + el_z) / 2, a["upper_arm"])
        add(f"{side} forearm", (el_x + hand_x) / 2, (el_z + hand_z) / 2, a["forearm"])
        add(f"{side} hand", hand_x, hand_z, a["hand"])
    return np.array(positions), np.array(amps, dtype=complex), names


def person_ranges(t, p, lam_m):
    pos, amps, _ = person_positions(t, p, lam_m)
    return ranges_from_positions(pos), amps


# name: (range function, config key (None = whole config), reference amplitude key)
TARGETS = {
    "Drone (quadcopter)": (drone_ranges, "drone", "body_amplitude"),
    "Bird (basic)": (bird_basic_ranges, "bird_basic", "body_amplitude"),
    "Bird (advanced)": (bird_advanced_ranges, "bird_advanced", "body_amplitude"),
    "Bird flock": (flock_ranges, None, "body_amplitude"),
    "Walking person": (person_ranges, "person", None),
}


def rotor_signature_numbers(rate_hz, blades_per_rotor, blade_length_m,
                            carrier_freq_hz, elevation_angle_deg):
    """Flash rate, HERM line spacing and blade Doppler extent for one rotor,
    from the relations in the drone_ranges() docstring."""
    n = blades_per_rotor
    flash_rate_hz = n * rate_hz if n % 2 == 0 else 2 * n * rate_hz
    herm_spacing_hz = n * rate_hz
    v_tip = 2 * np.pi * rate_hz * blade_length_m
    v_tip_los = v_tip * np.cos(np.deg2rad(elevation_angle_deg))
    return {"flash_rate_hz": flash_rate_hz,
            "flash_interval_ms": 1e3 / flash_rate_hz,
            "herm_spacing_hz": herm_spacing_hz,
            "tip_speed_m_per_s": v_tip,
            "blade_doppler_extent_hz": 2 * v_tip_los / wavelength_m(carrier_freq_hz)}


# --------------------------------------------------------------------------
# Signal model and processing
# --------------------------------------------------------------------------
def radar_return(ranges_m, amplitudes, lam_m):
    if ranges_m.ndim != 2 or amplitudes.shape != (ranges_m.shape[0],):
        raise ValueError("ranges must be (n_scatterers, n_samples), amplitudes (n_scatterers,)")
    out = np.zeros(ranges_m.shape[1], dtype=complex)
    for r_k, a_k in zip(ranges_m, amplitudes):      # one scatterer at a time: low memory
        out += a_k * np.exp(-4j * np.pi * r_k / lam_m)
    return out


def add_noise(signal, snr_db, reference_amplitude, rng):
    """Complex white Gaussian noise with total power reference_amplitude**2 / SNR."""
    noise_power = reference_amplitude**2 / 10 ** (snr_db / 10)
    noise = rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)
    return signal + np.sqrt(noise_power / 2) * noise


def max_doppler_hz(ranges_m, t, lam_m):
    """Largest |Doppler| of any scatterer, from the per-sample range change."""
    range_rate = np.diff(ranges_m, axis=1) / np.diff(t)
    return float(np.max(np.abs(2 * range_rate / lam_m)))


class AliasingWarning(UserWarning):
    """Some scatterer's Doppler is outside +/- PRF/2, so it wraps round."""


def check_no_aliasing(ranges_m, t, lam_m, prf_hz, name):
    """Warn (AliasingWarning) if any scatterer's Doppler is outside +/- PRF/2.
    The simulation still runs, so the wrapped (aliased) signature can be
    seen; turn the warning into an error with
    warnings.simplefilter("error", md.AliasingWarning)."""
    fmax = max_doppler_hz(ranges_m, t, lam_m)
    if fmax >= prf_hz / 2:
        warnings.warn(
            f"{name}: max Doppler {fmax:.0f} Hz is above PRF/2 = {prf_hz / 2:.0f} Hz, so the "
            f"signature aliases (wraps round the Doppler axis). A PRF of at least "
            f"{2.2 * fmax:.0f} Hz (twice the max Doppler plus a 10% margin) avoids this.",
            AliasingWarning, stacklevel=3)
    return fmax


def check_body_doppler(t, closing_speed_m_per_s, carrier_freq_hz, prf_hz):
    """Validation: a lone constant-speed point must peak at f = 2v/lambda."""
    lam = wavelength_m(carrier_freq_hz)
    r, a = point_ranges(t, 100.0, closing_speed_m_per_s, 1.0)
    spec = np.fft.fftshift(np.abs(np.fft.fft(radar_return(r, a, lam))))
    freqs = np.fft.fftshift(np.fft.fftfreq(t.size, 1 / prf_hz))
    expected = float(doppler_hz(closing_speed_m_per_s, carrier_freq_hz))
    measured = float(freqs[np.argmax(spec)])
    if abs(measured - expected) > prf_hz / t.size:
        raise AssertionError(f"Doppler check failed: measured {measured}, expected {expected}")
    return measured, expected


def simulate_target(name, cfg, t=None):
    """Return (signal, max_doppler_hz) for one target from the config.
    Each target gets its own noise stream (radar seed + target index)."""
    radar = cfg["radar"]
    fn, key, amp_key = TARGETS[name]
    t = time_axis(radar) if t is None else t
    rng = np.random.default_rng([radar["seed"], list(TARGETS).index(name)])
    lam = wavelength_m(radar["carrier_freq_hz"])
    if key is None:                     # the flock is built from the whole config
        r, a = fn(t, cfg, lam)
        reference_amplitude = cfg["bird_advanced"][amp_key]
    elif amp_key is None:               # the person: reference is the torso
        r, a = fn(t, cfg[key], lam)
        reference_amplitude = cfg[key]["amplitudes"]["torso"]
    else:
        r, a = fn(t, cfg[key], lam)
        reference_amplitude = cfg[key][amp_key]
    fmax = check_no_aliasing(r, t, lam, radar["prf_hz"], name)
    sig = add_noise(radar_return(r, a, lam), radar["snr_db"], reference_amplitude, rng)
    return sig, fmax


def spectrogram_db(signal, prf_hz, window_samples, overlap_fraction, dynamic_range_db):
    """Two-sided STFT power in dB, normalised to its peak, frequency axis
    centred on 0 Hz. Only full windows are used (no zero padding)."""
    if window_samples > signal.size:
        raise ValueError(f"STFT window ({window_samples} samples) is longer than the signal "
                         f"({signal.size} samples). Use a shorter window or a longer duration.")
    f, tt, Z = stft(signal, fs=prf_hz, window="hann", nperseg=window_samples,
                    noverlap=int(window_samples * overlap_fraction),
                    return_onesided=False, boundary=None, padded=False)
    f, Z = np.fft.fftshift(f), np.fft.fftshift(Z, axes=0)
    p_db = 20 * np.log10(np.abs(Z) + 1e-12)
    p_db -= p_db.max()
    return f, tt, np.maximum(p_db, -dynamic_range_db)


def plot_spectrogram(ax, signal, prf_hz, carrier_freq_hz, window_samples,
                     overlap_fraction, dynamic_range_db, title, ylim_hz=None,
                     time_scale=1.0, time_label="Time (s)"):
    """Draw one spectrogram with a Doppler (Hz) axis on the left and the
    equivalent line-of-sight closing speed (m/s) on the right."""
    lam = wavelength_m(carrier_freq_hz)
    f, tt, p_db = spectrogram_db(signal, prf_hz, window_samples,
                                 overlap_fraction, dynamic_range_db)
    im = ax.pcolormesh(tt * time_scale, f, p_db, shading="auto", cmap="jet")
    if ylim_hz is not None:
        ax.set_ylim(*ylim_hz)
    ax.set_title(title)
    ax.set_xlabel(time_label)
    ax.set_ylabel("Doppler (Hz)")
    sec = ax.secondary_yaxis("right", functions=(lambda fd: fd * lam / 2,
                                                 lambda v: 2 * v / lam))
    sec.set_ylabel(SPEED_AXIS_LABEL)
    return im


# --------------------------------------------------------------------------
# Geometry diagrams: drawn from the same position functions the simulation
# uses, so the pictures always match the model.
# --------------------------------------------------------------------------
def _side_view(ax, start_range_m, altitude_m, approach_speed_m_per_s, label):
    """Radar at the origin, target at (range, height), line of sight."""
    el = elevation_deg(start_range_m, altitude_m)
    ax.plot([0, start_range_m], [0, altitude_m], "k--", lw=1)
    ax.plot(0, 0, marker="^", ms=14, color="tab:blue")
    ax.annotate("Radar", (0, 0), xytext=(4, -10), fontsize=9)
    ax.plot(start_range_m, altitude_m, "o", ms=10, color="tab:red")
    ax.annotate(label, (start_range_m, altitude_m), xytext=(-30, 10),
                textcoords="offset points", fontsize=9)
    ax.annotate("", xy=(start_range_m - 25, altitude_m), xytext=(start_range_m, altitude_m),
                arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate(f"{approach_speed_m_per_s:g} m/s", (start_range_m - 25, altitude_m),
                xytext=(0, 6), textcoords="offset points", fontsize=8)
    ax.annotate(f"elevation {el:.1f}°", (22, 22 * altitude_m / start_range_m),
                xytext=(8, -14), textcoords="offset points", fontsize=9)
    ax.set_xlim(-10, start_range_m + 15)
    ax.set_ylim(-8, altitude_m * 1.6 + 5)
    ax.set_xlabel("Distance from radar, x (m)")
    ax.set_ylabel("Height, z (m)")
    ax.set_title("Side view: radar geometry")


def plot_drone_geometry(cfg):
    """Three panels: top view of the scatterers at one instant, one rotor
    turning (with the broadside, flashing positions marked), and the radar
    geometry. Returns the figure."""
    import matplotlib.pyplot as plt
    p = cfg["drone"]
    lam = wavelength_m(cfg["radar"]["carrier_freq_hz"])
    n_rot = len(p["rotor_rate_hz"])
    n_blade = p["blades_per_rotor"]
    n_pts = max(p["min_points_per_blade"], int(np.ceil(4 * p["blade_length_m"] / lam)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)

    # 1. top view at t = 0, plus blade-tip circles
    t = np.linspace(0, 0.02, 400)
    pos, _ = drone_positions(t, p, lam)
    rel = pos - pos[0]                                  # relative to the body
    ax = axes[0]
    ax.plot(0, 0, "s", ms=12, color="0.3", label="Body (1 point)")
    for k in range(n_rot):
        first = 1 + k * n_blade * n_pts
        tip = rel[first + n_pts - 1]
        ax.plot(tip[0], tip[1], "-", color="0.8", lw=1)      # tip path
        for b in range(n_blade):
            idx = slice(first + b * n_pts, first + (b + 1) * n_pts)
            ax.plot(rel[idx, 0, 0], rel[idx, 1, 0], ".", ms=4, color="tab:red",
                    label="Blade points" if (k == 0 and b == 0) else None)
        hub_x, hub_y = rel[first:first + n_pts, 0, 0].mean(), rel[first:first + n_pts, 1, 0].mean()
        hub = np.array([p["arm_offset_m"] * np.cos(np.pi / 4 + 2 * np.pi * k / n_rot),
                        p["arm_offset_m"] * np.sin(np.pi / 4 + 2 * np.pi * k / n_rot)])
        ax.plot([0, hub[0]], [0, hub[1]], "-", color="0.5", lw=3)
        ax.text(hub[0], hub[1] + 0.155 * np.sign(hub[1]) - 0.02,
                f"{p['rotor_rate_hz'][k]:g} rev/s\n{'anticlockwise' if k % 2 == 0 else 'clockwise'}",
                ha="center", fontsize=8)
    ax.annotate("to radar", xy=(-0.42, 0), xytext=(-0.22, 0), ha="center", va="center",
                arrowprops=dict(arrowstyle="->", lw=1.5), fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(-0.45, 0.45)
    ax.set_ylim(-0.45, 0.45)
    ax.set_xlabel("x (m), along the line to the radar")
    ax.set_ylabel("y (m), sideways")
    ax.set_title(f"Top view: {n_rot} rotors x {n_blade} blades, {n_pts} points per blade")
    ax.legend(loc="lower right", fontsize=8)

    # 2. one rotor turning: blade positions every 1/16 of a revolution
    ax = axes[1]
    rate = p["rotor_rate_hz"][0]
    angles = np.arange(16) / 16 * 2 * np.pi
    for a in angles:
        broadside = np.isclose(np.mod(a, np.pi), np.pi / 2)
        for b in range(n_blade):
            ang = a + 2 * np.pi * b / n_blade
            ax.plot([0, p["blade_length_m"] * np.cos(ang)], [0, p["blade_length_m"] * np.sin(ang)],
                    "-", color="tab:red" if broadside else "0.75", lw=3 if broadside else 1)
    ax.plot(0, 0, "o", color="0.3")
    ax.annotate("to radar", xy=(-0.2, 0), xytext=(-0.15, 0), ha="center", va="center",
                arrowprops=dict(arrowstyle="->", lw=1.5), fontsize=9)
    ax.text(0, -0.17, "Red: blade broadside to the radar line of sight.\n"
            "All points on the blade are then the same distance\nfrom the radar and add up "
            "in phase: a blade flash.\n"
            f"At {rate:g} rev/s with {n_blade} blades: a flash every "
            f"{rotor_signature_numbers(rate, n_blade, p['blade_length_m'], 10e9, 0)['flash_interval_ms']:.1f} ms.",
            ha="center", va="top", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlim(-0.22, 0.22)
    ax.set_ylim(-0.32, 0.17)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("One rotor turning (top view)")

    # 3. radar geometry
    _side_view(axes[2], p["start_range_m"], p["altitude_m"], p["approach_speed_m_per_s"], "Drone")
    fig.suptitle("Drone model: where the scatterers are and how they move")
    return fig


def plot_bird_geometry(cfg):
    """Four panels: front views of the basic and advanced wing over one flap
    cycle (colour = time), a top view of the advanced wing showing the
    forearm sweep, and the radar geometry. The advanced bird is shown with
    flapping on and no random variation, so one clean cycle is visible."""
    import matplotlib.pyplot as plt
    lam = wavelength_m(cfg["radar"]["carrier_freq_hz"])
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8), constrained_layout=True)
    cmap = plt.get_cmap("viridis")

    def snapshots(positions, t, period_s, n_snap):
        rel = positions - positions[0]
        idx = [int(np.argmin(np.abs(t - k * period_s / n_snap))) for k in range(n_snap)]
        return rel, idx

    # basic bird, one cycle
    pb = cfg["bird_basic"]
    period = 1 / pb["flap_rate_hz"]
    t = np.linspace(0, period, 401)
    pos, _ = bird_basic_positions(t, pb, lam)
    rel, idx = snapshots(pos, t, period, 12)
    ax = axes[0]
    for j, i in enumerate(idx):
        c = cmap(j / len(idx))
        ax.plot(rel[1:, 1, i], rel[1:, 2, i], ".", ms=4, color=c)
    ax.plot(0, 0, "o", ms=9, color="0.3")
    ax.set_title(f"Basic bird, front view: one {pb['flap_rate_hz']:g} Hz beat")

    # advanced bird: flapping on, no randomness
    pa = dict(cfg["bird_advanced"], flap_bout_s=[100.0, 100.0], glide_s=[1.0, 1.0],
              rate_jitter_fraction=0.0, amplitude_jitter_fraction=0.0,
              speed_variation_fraction=0.0, body_bob_m=0.0)
    period = 1 / pa["flap_rate_hz"]
    t = np.linspace(0, period, 401)
    pos, _ = bird_advanced_positions(t, pa, lam)
    rel, idx = snapshots(pos, t, period, 12)
    n = pa["points_per_segment"]
    ax = axes[1]
    for j, i in enumerate(idx):
        c = cmap(j / len(idx))
        for side in range(2):
            start = 1 + side * 2 * n
            wing = rel[start:start + 2 * n, :, i]
            ax.plot(wing[:, 1], wing[:, 2], "-", color=c, lw=1)
            ax.plot(wing[:, 1], wing[:, 2], ".", ms=4, color=c)
    ax.plot(0, 0, "o", ms=9, color="0.3")
    ax.set_title("Advanced bird, front view: upper arm + forearm")

    for ax in axes[:2]:
        ax.set_aspect("equal")
        ax.set_xlim(-0.4, 0.4)
        ax.set_ylim(-0.3, 0.35)
        ax.set_xlabel("y (m), sideways")
        ax.set_ylabel("z (m), up")
        ax.text(0, -0.27, "radar is in front of and below the bird", ha="center", fontsize=8)

    # advanced bird, top view: forearm sweep
    ax = axes[2]
    for j, i in enumerate(idx):
        c = cmap(j / len(idx))
        for side in range(2):
            start = 1 + side * 2 * n
            wing = rel[start:start + 2 * n, :, i]
            ax.plot(wing[:, 1], wing[:, 0], "-", color=c, lw=1)
    ax.plot(0, 0, "o", ms=9, color="0.3")
    ax.annotate("to radar", xy=(0, -0.16), xytext=(0, -0.06), ha="center",
                arrowprops=dict(arrowstyle="->", lw=1.5), fontsize=9)
    ax.text(0, 0.17, "forearm swept back (away from the radar)\non the upstroke",
            ha="center", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlim(-0.4, 0.4)
    ax.set_ylim(-0.18, 0.24)
    ax.set_xlabel("y (m), sideways")
    ax.set_ylabel("x (m), away from the radar")
    ax.set_title("Advanced bird, top view")

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=axes[:3], label="Time through one wing beat (fraction)", shrink=0.8)

    _side_view(axes[3], pb["start_range_m"], pb["altitude_m"], pb["approach_speed_m_per_s"], "Bird")
    fig.suptitle("Bird models: where the scatterers are and how they move "
                 "(dots = scatterer points, colour = time)")
    return fig


def plot_person_geometry(cfg):
    """Stick figure of the walking person at eight points through one
    stride (side view, colour = time), the segment points, and each
    segment's speed over two strides. Returns the figure."""
    import matplotlib.pyplot as plt
    p = cfg["person"]
    lam = wavelength_m(cfg["radar"]["carrier_freq_hz"])
    period = 1 / p["gait_rate_hz"]
    t = np.linspace(0, 2 * period, 2001)
    pos, _, names = person_positions(t, p, lam)
    x, z = pos[:, 0, :], pos[:, 2, :]
    i_torso = names.index("torso")
    hip_x, hip_z = x[i_torso], z[i_torso] - 0.25
    sh_z = hip_z + p["shoulder_above_hip_m"]
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.3, 1]},
                             constrained_layout=True)

    ax = axes[0]
    snaps = np.linspace(0, period, 9)[:-1]
    for j, ts in enumerate(snaps):
        i = int(np.argmin(np.abs(t - ts)))
        shift = -j * 0.55                                  # spread the figures out
        c = cmap(j / len(snaps))
        hx, hz = hip_x[i], hip_z[i]
        for side in ("right", "left"):
            th, ft = names.index(f"{side} thigh"), names.index(f"{side} foot")
            knee_x, knee_z = 2 * x[th, i] - hx, 2 * z[th, i] - hz
            ua, hd = names.index(f"{side} upper arm"), names.index(f"{side} hand")
            el_x, el_z = 2 * x[ua, i] - hx, 2 * z[ua, i] - sh_z[i]
            style = "-" if side == "right" else "--"
            ax.plot(np.array([hx, knee_x, x[ft, i]]) - hx + shift, [hz, knee_z, z[ft, i]],
                    style, color=c, lw=2)
            ax.plot(np.array([hx, el_x, x[hd, i]]) - hx + shift, [sh_z[i], el_z, z[hd, i]],
                    style, color=c, lw=1.5)
        ax.plot([shift, shift], [hz, sh_z[i] + 0.2], "-", color=c, lw=3)
        ax.plot(x[:, i] - hx + shift, z[:, i], ".", color="k", ms=4)
    ax.annotate("walking towards the radar", xy=(-4.6, 1.9), xytext=(-2.2, 1.9),
                va="center", arrowprops=dict(arrowstyle="->", lw=1.5), fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(-4.7, 0.6)
    ax.set_ylim(-0.05, 2.05)
    ax.set_xticks([])
    ax.set_ylabel("Height (m)")
    ax.set_title("One stride, side view (solid = right limbs, dashed = left; dots = scatterers)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=ax, label="Time through one stride (fraction)", shrink=0.7)

    ax = axes[1]
    speed = -np.gradient(x, t, axis=1)                    # approach speed of each point
    show = ["torso", "right thigh", "right shin", "right foot", "right hand", "left foot"]
    for n in show:
        ax.plot(t, speed[names.index(n)], label=n, lw=2 if "foot" in n else 1.2,
                ls="--" if n.startswith("left") else "-")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Approach speed (m/s)")
    ax.set_title("Segment speeds: feet stop, then swing at about 4x body speed")
    ax.legend(fontsize=8, ncol=2)
    fig.suptitle("Walking person model: where the scatterers are and how they move")
    return fig



# --------------------------------------------------------------------------
# Range-time intensity (RTI)
# --------------------------------------------------------------------------
POSITION_FUNCTIONS = {
    "Drone (quadcopter)": (drone_positions, "drone"),
    "Bird (basic)": (bird_basic_positions, "bird_basic"),
    "Bird (advanced)": (bird_advanced_positions, "bird_advanced"),
    "Walking person": (person_positions, "person"),
}


def rti_target(name, cfg, t):
    """Slant ranges (n_scatterers, n_profiles) and complex amplitudes of one
    target in the RTI scenario. Amplitudes are scaled so that the target's
    total (incoherent) RCS is rti.targets[name].rcs_m2."""
    fn, key = POSITION_FUNCTIONS[name]
    scenario = cfg["rti"]["targets"][name]
    p = dict(cfg[key], start_range_m=scenario["start_range_m"],
             approach_speed_m_per_s=scenario["approach_speed_m_per_s"])
    lam = wavelength_m(cfg["radar"]["carrier_freq_hz"])
    out = fn(t, p, lam)
    pos, amps = out[0], out[1]
    scale = np.sqrt(scenario["rcs_m2"] / np.sum(np.abs(amps) ** 2))
    return ranges_from_positions(pos), amps * scale


def clutter_scatterers(t, cfg):
    """Ranges (n, n_profiles) and amplitudes of stationary ground clutter."""
    c = cfg["rti"]["clutter"]
    rng = np.random.default_rng(c["seed"])
    base = np.arange(c["range_m"][0], c["range_m"][1], c["spacing_m"])
    base = base + rng.uniform(0, c["spacing_m"], base.size)
    amps = np.sqrt(c["rcs_m2"]) * np.exp(2j * np.pi * rng.uniform(size=base.size))
    ranges = np.array([b + c["wander_m"] * smooth_noise(t, c["wander_correlation_s"], rng)
                       for b in base])
    return ranges, amps


def simulate_rti_profiles(names, cfg):
    """Complex range profiles over time for one or more targets (plus ground
    clutter if rti.clutter.enabled).

    Each profile is a stepped-frequency sweep across rti.bandwidth_hz around
    the radar carrier, taken as instantaneous (stop-and-hop), Hann-weighted
    and inverse-FFT'd to range. Echo amplitude is sqrt(RCS) / R^2 relative to
    the reference target; noise is set by reference_snr_db.

    Returns (time_s, range_m, profiles, noise_floor): profiles has shape
    (n_ranges, n_profiles) and noise_floor is the mean noise power per cell."""
    r_cfg = cfg["rti"]
    n_freq = int(round(r_cfg["bandwidth_hz"] / r_cfg["frequency_step_hz"]))
    freqs = cfg["radar"]["carrier_freq_hz"] + r_cfg["frequency_step_hz"] * (
        np.arange(n_freq) - n_freq / 2)
    n_prof = int(round(r_cfg["duration_s"] * r_cfg["profile_rate_hz"]))
    if n_prof < 2:
        raise ValueError("RTI needs at least 2 profiles")
    t = np.arange(n_prof) / r_cfg["profile_rate_hz"]
    unambiguous_m = SPEED_OF_LIGHT_M_PER_S / (2 * r_cfg["frequency_step_hz"])

    sources = [rti_target(name, cfg, t) + (name,) for name in names]
    if r_cfg["clutter"]["enabled"]:
        sources.append(clutter_scatterers(t, cfg) + ("clutter",))
    data = np.zeros((n_prof, n_freq), dtype=complex)
    for ranges, amps, name in sources:
        if ranges.max() >= unambiguous_m:
            raise ValueError(f"{name} is beyond the unambiguous range of {unambiguous_m:.0f} m")
        gain = (r_cfg["reference_range_m"] / ranges) ** 2          # two-way R^-4 in power
        for r_k, a_k, g_k in zip(ranges, amps, gain):
            data += (a_k * g_k)[:, None] * np.exp(
                -4j * np.pi * np.outer(r_k, freqs) / SPEED_OF_LIGHT_M_PER_S)

    window = np.hanning(n_freq)
    # noise per frequency sample so that a 1 m^2 target at the reference
    # range has reference_snr_db after range compression
    noise_var = window.sum() ** 2 / (np.sum(window**2) * 10 ** (r_cfg["reference_snr_db"] / 10))
    rng = np.random.default_rng(r_cfg["seed"])
    data += np.sqrt(noise_var / 2) * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))

    n_fft = 4 * n_freq                                              # 4x interpolation in range
    profiles = np.fft.ifft(data * window, n=n_fft, axis=1) * n_fft  # undo numpy's 1/n
    range_m = np.arange(n_fft) * unambiguous_m / n_fft
    return t, range_m, profiles.T, noise_var * np.sum(window**2)


def power_above_noise_db(profiles, noise_floor):
    return 10 * np.log10(np.abs(profiles) ** 2 / noise_floor + 1e-12)


def simulate_rti(names, cfg):
    """Range-time intensity in dB above the noise floor: (time_s, range_m,
    power_db) with power_db of shape (n_ranges, n_profiles)."""
    t, range_m, profiles, noise_floor = simulate_rti_profiles(names, cfg)
    return t, range_m, power_above_noise_db(profiles, noise_floor)


def mti_filter(x, n_pulses):
    """Moving target indication: an n-pulse binomial canceller along the last
    axis (slow time). 2 pulses: x[n] - x[n-1]; 3 pulses: x[n] - 2x[n-1] +
    x[n-2]. Stationary echoes (0 Hz) cancel; echoes near multiples of the
    pulse/profile rate (blind speeds) cancel too. Output is scaled so that
    white noise keeps the same power, and is n_pulses - 1 samples shorter."""
    if n_pulses < 2:
        raise ValueError("an MTI canceller needs at least 2 pulses")
    coeffs = np.array([1.0])
    for _ in range(n_pulses - 1):
        coeffs = np.convolve(coeffs, [1.0, -1.0])
    out = np.zeros(x.shape[:-1] + (x.shape[-1] - n_pulses + 1,), dtype=complex)
    for k, c_k in enumerate(coeffs):
        out += c_k * x[..., n_pulses - 1 - k: x.shape[-1] - k]
    return out / np.sqrt(np.sum(coeffs**2))


def add_static_clutter(signal, t, clutter_to_noise_db, snr_db, reference_amplitude,
                       wander_m, wander_correlation_s, lam_m, rng):
    """Add a stationary clutter echo (e.g. the ground in the target's range
    cell) to a slow-time signal. Its power is clutter_to_noise_db above the
    noise used by add_noise(); a small random movement (wind) gives it a
    narrow Doppler spread around 0 Hz."""
    noise_power = reference_amplitude**2 / 10 ** (snr_db / 10)
    amplitude = np.sqrt(noise_power * 10 ** (clutter_to_noise_db / 10))
    wander = wander_m * smooth_noise(t, wander_correlation_s, rng)
    return signal + amplitude * np.exp(1j * rng.uniform(0, 2 * np.pi)) * np.exp(
        -4j * np.pi * wander / lam_m)


def plot_rti(ax, t, range_m, power_db, title, range_lim_m=None, max_db=60.0):
    """Draw an RTI: range against time, colour = power above noise (dB)."""
    im = ax.pcolormesh(t, range_m, power_db, shading="auto", cmap="jet",
                       vmin=0.0, vmax=max_db)
    if range_lim_m is not None:
        ax.set_ylim(*range_lim_m)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Range (m)")
    ax.set_title(title)
    return im


def track_power_db(t, range_m, power_db, name, cfg, half_width_m):
    """Strongest echo within half_width_m of the target's body range, for
    each profile: how the echo strength fluctuates along the track."""
    ranges, _ = rti_target(name, cfg, t)
    body = ranges[0]
    out = np.empty(t.size)
    for i, rb in enumerate(body):
        sel = np.abs(range_m - rb) <= half_width_m
        if not np.any(sel):
            raise ValueError("half_width_m is smaller than the range sample spacing")
        out[i] = power_db[sel, i].max()
    return out


def expected_snr_db(rcs_m2, range_m, cfg):
    """Radar-equation SNR after range compression: reference_snr_db for a
    1 m^2 target at reference_range_m, scaling as RCS / R^4."""
    r = cfg["rti"]
    return (r["reference_snr_db"] + 10 * np.log10(rcs_m2)
            - 40 * np.log10(np.asarray(range_m) / r["reference_range_m"]))


def clutter_notch(signal, fs_hz, cutoff_hz, order):
    """Zero-Doppler clutter notch for a slow-time signal: a zero-phase
    Butterworth high-pass filter applied to the complex samples. Everything
    within about +/- cutoff_hz of 0 Hz is suppressed; the response is
    symmetric, so approaching and receding echoes are treated alike."""
    from scipy.signal import butter, sosfiltfilt
    if not 0 < cutoff_hz < fs_hz / 2:
        raise ValueError("cutoff_hz must be between 0 and half the sample rate")
    sos = butter(order, cutoff_hz, btype="highpass", fs=fs_hz, output="sos")
    return sosfiltfilt(sos, signal.real) + 1j * sosfiltfilt(sos, signal.imag)


def mti_response_db(doppler_hz, rate_hz, n_pulses):
    """Power response of the n-pulse canceller (normalised as in
    mti_filter) at a given Doppler, for a profile/pulse rate rate_hz."""
    h2 = (2 * np.sin(np.pi * np.asarray(doppler_hz) / rate_hz)) ** (2 * (n_pulses - 1))
    coeffs = np.array([1.0])
    for _ in range(n_pulses - 1):
        coeffs = np.convolve(coeffs, [1.0, -1.0])
    return 10 * np.log10(h2 / np.sum(coeffs**2) + 1e-12)
