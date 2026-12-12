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
* Bird wings and human limbs: rough, diffuse surfaces, so each point has a
  fixed random phase. The total power of a segment does not depend on how
  many points are used.
"""

import copy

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
            "rotor_rate_hz": [95.0, 100.0, 105.0, 110.0],   # mean rate of each rotor
            # Flight control keeps adjusting each motor, so rotor speeds wander.
            # Set to 0 for perfectly constant rotors (straight HERM lines).
            "rotor_rate_variation_fraction": 0.03,
            "rotor_rate_correlation_s": 0.1,
            "rotor_seed": 3,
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
            # Legs and arms are pendulums about the hip. A real foot stops on
            # the ground during each step; here it keeps swinging, so the feet
            # briefly move backwards (negative Doppler, down to about -1.4 m/s).
            "start_range_m": 100.0,
            "altitude_m": 1.0,             # hip height
            "approach_speed_m_per_s": 1.4,
            "torso_amplitude": 1.0,
            "gait_rate_hz": 1.0,           # strides per second (2 steps)
            "leg_length_m": 0.9,
            "leg_swing_deg": 30.0,
            "arm_length_m": 0.6,
            "arm_swing_deg": 25.0,
            "points_per_limb": 10,
            "limb_amplitude": 0.3,         # rms amplitude of one whole limb (diffuse)
            "scatter_seed": 9,
        },
        "stft": {
            # fast blades need short windows, slow limbs need long ones
            "window_samples": {"Drone (quadcopter)": 256,   # 12.8 ms at 20 kHz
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
    x_body = p["start_range_m"] - p["approach_speed_m_per_s"] * t
    alt = np.full_like(t, p["altitude_m"])
    zero = np.zeros_like(t)
    positions = [(x_body, zero, alt)]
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
                y = hub_y + rad * np.sin(angle)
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
    """Bird flying straight at the radar, wings spanning sideways (y) and
    flapping in the y-z plane. Each wing = upper arm + forearm, with
    flap-glide flight, an asymmetric stroke, the forearm swept back (away
    from the radar) on the upstroke, a bobbing body and random variation."""
    rng_speed, rng_rate, rng_amp, rng_env, rng_scatter = spawn_rngs(p["behaviour_seed"], 5)
    dt = t[1] - t[0]

    speed = p["approach_speed_m_per_s"] * positive_factor(
        p["speed_variation_fraction"], smooth_noise(t, 1.0, rng_speed), "speed")
    x_body = p["start_range_m"] - integrate(speed, dt)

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

    z_body = p["altitude_m"] - p["body_bob_m"] * env * w_upper   # up on the downstroke
    positions = [(x_body, np.zeros_like(t), z_body)]
    amps = [complex(p["body_amplitude"])]
    n = p["points_per_segment"]
    s_up = (np.arange(n) + 0.5) * p["upper_arm_length_m"] / n
    s_fore = (np.arange(n) + 0.5) * p["forearm_length_m"] / n
    for side in (+1, -1):
        wrist_y = side * p["upper_arm_length_m"] * np.cos(theta_upper)
        wrist_z = p["upper_arm_length_m"] * np.sin(theta_upper)
        for s, a in zip(s_up, diffuse_amplitudes(n, p["segment_amplitude"], rng_scatter)):
            y = side * s * np.cos(theta_upper)
            z = z_body + s * np.sin(theta_upper)
            positions.append((x_body, y, z))
            amps.append(a)
        for s, a in zip(s_fore, diffuse_amplitudes(n, p["segment_amplitude"], rng_scatter)):
            # the bird flies towards -x, so "swept back" means towards +x
            x = x_body + s * np.sin(sweep)
            y = wrist_y + side * s * np.cos(sweep) * np.cos(theta_fore)
            z = z_body + wrist_z + s * np.cos(sweep) * np.sin(theta_fore)
            positions.append((x, y, z))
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


def person_ranges(t, p, lam_m):
    """Walking person: torso point plus legs and arms as pendulums swinging
    towards/away from the radar. Left/right limbs swing in antiphase and each
    arm opposite to the leg on the same side (arms approximated at hip
    height). Simplification: real feet stop during each step; these keep
    swinging, so they briefly move backwards."""
    rng = np.random.default_rng(p["scatter_seed"])
    x_torso = p["start_range_m"] - p["approach_speed_m_per_s"] * t
    alt = p["altitude_m"]
    ranges = [np.sqrt(x_torso**2 + alt**2)]
    amps = [complex(p["torso_amplitude"])]
    w = 2 * np.pi * p["gait_rate_hz"]
    limbs = [(p["leg_length_m"], p["leg_swing_deg"], 0.0),
             (p["leg_length_m"], p["leg_swing_deg"], np.pi),
             (p["arm_length_m"], p["arm_swing_deg"], np.pi),
             (p["arm_length_m"], p["arm_swing_deg"], 0.0)]
    n = p["points_per_limb"]
    for length, swing_deg, phase in limbs:
        theta = np.deg2rad(swing_deg) * np.sin(w * t + phase)
        for s, a in zip((np.arange(n) + 0.5) * length / n,
                        diffuse_amplitudes(n, p["limb_amplitude"], rng)):
            x = x_torso - s * np.sin(theta)       # theta > 0: limb forward (towards radar)
            z = alt - s * np.cos(theta)
            ranges.append(np.sqrt(x**2 + z**2))
            amps.append(a)
    return np.array(ranges), np.array(amps, dtype=complex)


# name: (range function, config key (None = whole config), reference amplitude key)
TARGETS = {
    "Drone (quadcopter)": (drone_ranges, "drone", "body_amplitude"),
    "Bird (basic)": (bird_basic_ranges, "bird_basic", "body_amplitude"),
    "Bird (advanced)": (bird_advanced_ranges, "bird_advanced", "body_amplitude"),
    "Bird flock": (flock_ranges, None, "body_amplitude"),
    "Walking person": (person_ranges, "person", "torso_amplitude"),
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
    phase = -4.0 * np.pi * ranges_m / lam_m
    return (amplitudes[:, None] * np.exp(1j * phase)).sum(axis=0)


def add_noise(signal, snr_db, reference_amplitude, rng):
    """Complex white Gaussian noise with total power reference_amplitude**2 / SNR."""
    noise_power = reference_amplitude**2 / 10 ** (snr_db / 10)
    noise = rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)
    return signal + np.sqrt(noise_power / 2) * noise


def max_doppler_hz(ranges_m, t, lam_m):
    """Largest |Doppler| of any scatterer, from the per-sample range change."""
    range_rate = np.diff(ranges_m, axis=1) / np.diff(t)
    return float(np.max(np.abs(2 * range_rate / lam_m)))


def check_no_aliasing(ranges_m, t, lam_m, prf_hz, name):
    """Fail loudly if any scatterer's Doppler is outside +/- PRF/2."""
    fmax = max_doppler_hz(ranges_m, t, lam_m)
    if fmax >= prf_hz / 2:
        raise ValueError(
            f"{name}: max Doppler {fmax:.0f} Hz is above PRF/2 = {prf_hz / 2:.0f} Hz, so the "
            f"signature would alias. Use a PRF of at least {2.2 * fmax:.0f} Hz "
            f"(twice the max Doppler plus a 10% margin).")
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
