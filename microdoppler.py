"""
microdoppler.py: shared code for the drone radar workshop notebooks.

A simple point-scatterer model of a CW / high-PRF radar. Each target is a set
of point scatterers whose positions change with time. The baseband return is

    s(t) = sum_k a_k * exp(-j * 4*pi * r_k(t) / wavelength) + noise

where r_k(t) is the range from the radar (at the origin) to scatterer k.
Spectrograms (short-time Fourier transforms) of s(t) show micro-Doppler.

ILLUSTRATIVE teaching model: amplitudes, geometry and motion laws are
simplified. Outputs are simulations, not measured data.

Sign convention: targets move along x; negative speed = approaching the
radar, which gives positive Doppler.
"""

import copy

import numpy as np
from scipy.constants import c as SPEED_OF_LIGHT_M_PER_S
from scipy.signal import stft
import matplotlib.pyplot as plt

TARGET_NAMES = ("Drone (quadcopter)", "Bird", "Walking person")


def default_config():
    """All physical parameters in one place. Returns a fresh copy each call,
    so notebooks can change values without affecting each other."""
    return copy.deepcopy({
        "radar": {
            "carrier_freq_hz": 10e9,       # X-band
            "prf_hz": 20e3,                # slow-time sample rate
            "duration_s": 1.0,
            "snr_db": 20.0,                # per-sample SNR relative to body
            "seed": 1,
        },
        "drone": {
            "start_range_m": 100.0,        # horizontal distance from radar
            "altitude_m": 30.0,
            "radial_speed_m_per_s": -3.0,  # negative = approaching
            "body_amplitude": 1.0,
            "arm_offset_m": 0.15,          # rotor hub distance from centre
            "blade_length_m": 0.12,
            "blades_per_rotor": 2,
            "points_per_blade": 15,
            "blade_point_amplitude": 0.04,
            "rotor_rate_hz": [95.0, 100.0, 105.0, 110.0],
        },
        "bird": {
            "start_range_m": 100.0,
            "altitude_m": 50.0,
            "radial_speed_m_per_s": -8.0,
            "body_amplitude": 1.0,
            "wing_length_m": 0.30,
            "points_per_wing": 15,
            "wing_point_amplitude": 0.05,
            "flap_rate_hz": 4.0,
            "flap_amplitude_deg": 40.0,
        },
        "bird_advanced": {
            # Geometry: bird flies along x towards the radar, wings span along
            # y and flap in the y-z plane; the radar sees them from below.
            "start_range_m": 100.0,
            "altitude_m": 50.0,
            "radial_speed_m_per_s": -8.0,      # mean speed; negative = approaching
            "speed_variation_fraction": 0.1,   # slow random speed changes (std)
            "body_amplitude": 1.0,
            "body_bob_m": 0.02,                # body rises/falls with each beat
            # two-segment wing (recommendation 2)
            "upper_arm_length_m": 0.18,
            "forearm_length_m": 0.14,
            "points_per_segment": 8,
            "wing_point_amplitude": 0.05,
            "upper_arm_flap_amplitude_deg": 35.0,
            "forearm_extra_amplitude_deg": 15.0,  # forearm swings further
            "forearm_phase_lag_deg": 30.0,        # forearm lags the upper arm
            "mean_wing_angle_deg": 5.0,           # dihedral, also the glide pose
            # asymmetric stroke and upstroke fold (recommendation 3)
            "downstroke_fraction": 0.6,        # share of each cycle spent going down
            "upstroke_sweep_deg": 40.0,        # forearm swept back on the upstroke
            # flap-glide behaviour (recommendation 1)
            "flap_rate_hz": 5.0,
            "flap_bout_s": [0.4, 1.0],         # min, max length of a flapping bout
            "glide_s": [0.3, 0.8],             # min, max length of a glide
            "ramp_s": 0.08,                    # time to start/stop flapping
            # beat-to-beat variation (recommendation 4)
            "rate_jitter_fraction": 0.08,      # std of flap-rate changes
            "amplitude_jitter_fraction": 0.1,  # std of flap-amplitude changes
            "jitter_correlation_s": 0.25,      # how quickly they wander
            "behaviour_seed": 7,               # separate from the noise seed
        },
        "person": {
            "start_range_m": 100.0,
            "altitude_m": 1.0,             # hip height
            "radial_speed_m_per_s": -1.4,
            "torso_amplitude": 1.0,
            "gait_rate_hz": 1.0,
            "leg_length_m": 0.9,
            "leg_swing_deg": 30.0,
            "arm_length_m": 0.6,
            "arm_swing_deg": 25.0,
            "points_per_limb": 10,
            "limb_point_amplitude": 0.1,
        },
        "stft": {
            # fast blades need short windows, slow limbs need long ones
            "window_samples": {"Drone (quadcopter)": 256,   # 12.8 ms at 20 kHz
                               "Bird": 1024,
                               "Walking person": 2048,
                               "Bird (advanced)": 1024},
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


def doppler_hz(radial_speed_m_per_s, carrier_freq_hz):
    """f_D = -2 v / lambda, with v > 0 meaning range increasing (receding)."""
    return -2 * np.asarray(radial_speed_m_per_s) / wavelength_m(carrier_freq_hz)


def time_axis(radar):
    n = int(round(radar["duration_s"] * radar["prf_hz"]))
    return np.arange(n) / radar["prf_hz"]


# --------------------------------------------------------------------------
# Targets: each returns ranges (n_scatterers, n_samples) and amplitudes
# --------------------------------------------------------------------------
def point_ranges(t, start_range_m, radial_speed_m_per_s, amplitude):
    """A single point moving at constant speed along the line of sight."""
    r = start_range_m + radial_speed_m_per_s * t
    return r[None, :], np.array([amplitude])


def drone_ranges(t, p):
    """Quadcopter: body point plus point scatterers along each rotor blade.
    Rotor discs are horizontal; hubs are spread evenly round the body."""
    x_body = p["start_range_m"] + p["radial_speed_m_per_s"] * t
    alt = p["altitude_m"]
    ranges, amps = [np.sqrt(x_body**2 + alt**2)], [p["body_amplitude"]]
    radii = np.linspace(0.0, p["blade_length_m"], p["points_per_blade"] + 1)[1:]
    n_rotors = len(p["rotor_rate_hz"])
    for k, rate_hz in enumerate(p["rotor_rate_hz"]):
        hub_angle = np.pi / 4 + 2 * np.pi * k / n_rotors
        hub_x = p["arm_offset_m"] * np.cos(hub_angle)
        hub_y = p["arm_offset_m"] * np.sin(hub_angle)
        for b in range(p["blades_per_rotor"]):
            angle = 2 * np.pi * rate_hz * t + 2 * np.pi * b / p["blades_per_rotor"]
            for rad in radii:
                x = x_body + hub_x + rad * np.cos(angle)
                y = hub_y + rad * np.sin(angle)
                ranges.append(np.sqrt(x**2 + y**2 + alt**2))
                amps.append(p["blade_point_amplitude"])
    return np.array(ranges), np.array(amps)


def bird_ranges(t, p):
    """Bird flying along the line of sight at altitude, wings flapping in the
    x-z plane. Seen from below, wing motion changes the range."""
    x_body = p["start_range_m"] + p["radial_speed_m_per_s"] * t
    alt = p["altitude_m"]
    ranges, amps = [np.sqrt(x_body**2 + alt**2)], [p["body_amplitude"]]
    flap = np.deg2rad(p["flap_amplitude_deg"]) * np.sin(2 * np.pi * p["flap_rate_hz"] * t)
    radii = np.linspace(0.0, p["wing_length_m"], p["points_per_wing"] + 1)[1:]
    for side in (+1, -1):
        for rad in radii:
            x = x_body + side * rad * np.cos(flap)
            z = alt + rad * np.sin(flap)
            ranges.append(np.sqrt(x**2 + z**2))
            amps.append(p["wing_point_amplitude"])
    return np.array(ranges), np.array(amps)


def person_ranges(t, p):
    """Walking person: torso point plus legs and arms as pendulums swinging
    towards/away from the radar. Left/right limbs in antiphase, each arm
    opposite to the leg on the same side (arms approximated at hip height)."""
    x_torso = p["start_range_m"] + p["radial_speed_m_per_s"] * t
    alt = p["altitude_m"]
    ranges, amps = [np.sqrt(x_torso**2 + alt**2)], [p["torso_amplitude"]]
    w = 2 * np.pi * p["gait_rate_hz"]
    limbs = [(p["leg_length_m"], p["leg_swing_deg"], 0.0),
             (p["leg_length_m"], p["leg_swing_deg"], np.pi),
             (p["arm_length_m"], p["arm_swing_deg"], np.pi),
             (p["arm_length_m"], p["arm_swing_deg"], 0.0)]
    for length, swing_deg, phase in limbs:
        theta = np.deg2rad(swing_deg) * np.sin(w * t + phase)
        for s in np.linspace(0.0, length, p["points_per_limb"] + 1)[1:]:
            x = x_torso + s * np.sin(theta)
            z = alt - s * np.cos(theta)
            ranges.append(np.sqrt(x**2 + z**2))
            amps.append(p["limb_point_amplitude"])
    return np.array(ranges), np.array(amps)


# --------------------------------------------------------------------------
# Advanced bird model: flap-glide, two-segment wing, asymmetric stroke,
# beat-to-beat variation. Still a simplified teaching model.
# --------------------------------------------------------------------------
def smooth_noise(t, correlation_s, rng):
    """Zero-mean, unit-std random signal that wanders on a time scale of
    correlation_s (white Gaussian knots, linearly interpolated)."""
    n_knots = int(np.ceil((t[-1] - t[0]) / correlation_s)) + 2
    knots_t = t[0] + correlation_s * np.arange(n_knots)
    return np.interp(t, knots_t, rng.normal(size=n_knots))


def flap_glide_envelope(t, bout_s, glide_s, ramp_s, rng):
    """0 = gliding, 1 = full flapping. Starts mid-bout, alternates random
    bout and glide lengths, with linear ramps of length ramp_s."""
    assert bout_s[0] <= bout_s[1] and glide_s[0] <= glide_s[1] and ramp_s > 0
    edges, state, now = [], 1.0, t[0] - rng.uniform(*bout_s) / 2
    while now < t[-1]:
        length = rng.uniform(*(bout_s if state == 1.0 else glide_s))
        edges.append((now, now + length, state))
        now += length
        state = 1.0 - state
    target = np.zeros_like(t)
    for start, end, value in edges:
        target[(t >= start) & (t < end)] = value
    kernel = max(1, int(round(ramp_s / (t[1] - t[0]))))
    padded = np.pad(target, kernel, mode="edge")   # avoid edge roll-off
    return np.convolve(padded, np.ones(kernel) / kernel, mode="same")[kernel:-kernel]


def stroke_waveform(phase_cycles, downstroke_fraction):
    """Wing position over a cycle, +1 = top, -1 = bottom. The downstroke
    takes downstroke_fraction of the cycle, the upstroke the rest.
    Also returns an upstroke indicator (0..1) used for wing folding."""
    d = downstroke_fraction
    assert 0.0 < d < 1.0
    u = np.mod(phase_cycles, 1.0)
    down = u < d
    w = np.where(down, np.cos(np.pi * u / d), -np.cos(np.pi * (u - d) / (1 - d)))
    upstroke = np.where(down, 0.0, np.sin(np.pi * (u - d) / (1 - d)))  # 0 at ends, 1 mid-upstroke
    return w, upstroke


def bird_advanced_ranges(t, p):
    """Bird flying along x towards the radar, wings spanning y and flapping
    in the y-z plane. Each wing = upper arm + forearm (point scatterers)."""
    rng = np.random.default_rng(p["behaviour_seed"])
    dt = t[1] - t[0]

    # body: slowly varying speed (rec. 4), integrated to position
    speed = p["radial_speed_m_per_s"] * (
        1 + p["speed_variation_fraction"] * smooth_noise(t, 1.0, rng))
    x_body = p["start_range_m"] + np.concatenate([[0.0], np.cumsum(speed[:-1]) * dt])

    # flapping: jittered rate integrated to phase, jittered amplitude,
    # flap-glide envelope (recs. 1 and 4)
    rate_hz = p["flap_rate_hz"] * (
        1 + p["rate_jitter_fraction"] * smooth_noise(t, p["jitter_correlation_s"], rng))
    assert np.all(rate_hz > 0), "rate jitter too large: flap rate went negative"
    phase_cycles = np.concatenate([[0.0], np.cumsum(rate_hz[:-1]) * dt])
    amp_scale = 1 + p["amplitude_jitter_fraction"] * smooth_noise(
        t, p["jitter_correlation_s"], rng)
    env = flap_glide_envelope(t, p["flap_bout_s"], p["glide_s"], p["ramp_s"], rng)

    # asymmetric stroke (rec. 3)
    w_upper, upstroke = stroke_waveform(phase_cycles, p["downstroke_fraction"])
    w_fore, _ = stroke_waveform(phase_cycles - p["forearm_phase_lag_deg"] / 360.0,
                                p["downstroke_fraction"])
    mean = np.deg2rad(p["mean_wing_angle_deg"])
    a_up = np.deg2rad(p["upper_arm_flap_amplitude_deg"]) * amp_scale * env
    a_fore = np.deg2rad(p["upper_arm_flap_amplitude_deg"]
                        + p["forearm_extra_amplitude_deg"]) * amp_scale * env
    theta_upper = mean + a_up * w_upper
    theta_fore = mean + a_fore * w_fore
    sweep = np.deg2rad(p["upstroke_sweep_deg"]) * upstroke * env   # folded back

    z_body = p["altitude_m"] - p["body_bob_m"] * env * w_upper     # up on downstroke
    ranges = [np.sqrt(x_body**2 + z_body**2)]
    amps = [p["body_amplitude"]]
    s_up = np.linspace(0, p["upper_arm_length_m"], p["points_per_segment"] + 1)[1:]
    s_fore = np.linspace(0, p["forearm_length_m"], p["points_per_segment"] + 1)[1:]
    for side in (+1, -1):
        # shoulder at the body; wrist at the end of the upper arm
        wrist_y = side * p["upper_arm_length_m"] * np.cos(theta_upper)
        wrist_z = p["upper_arm_length_m"] * np.sin(theta_upper)
        for s in s_up:
            y = side * s * np.cos(theta_upper)
            z = z_body + s * np.sin(theta_upper)
            ranges.append(np.sqrt(x_body**2 + y**2 + z**2))
            amps.append(p["wing_point_amplitude"])
        for s in s_fore:
            # forearm swept back (towards -x, away from radar) on the upstroke
            x = x_body - s * np.sin(sweep)
            y = wrist_y + side * s * np.cos(sweep) * np.cos(theta_fore)
            z = z_body + wrist_z + s * np.cos(sweep) * np.sin(theta_fore)
            ranges.append(np.sqrt(x**2 + y**2 + z**2))
            amps.append(p["wing_point_amplitude"])
    return np.array(ranges), np.array(amps)


TARGETS = {
    "Drone (quadcopter)": (drone_ranges, "drone", "body_amplitude"),
    "Bird": (bird_ranges, "bird", "body_amplitude"),
    "Walking person": (person_ranges, "person", "torso_amplitude"),
    "Bird (advanced)": (bird_advanced_ranges, "bird_advanced", "body_amplitude"),
}


# --------------------------------------------------------------------------
# Signal model and processing
# --------------------------------------------------------------------------
def radar_return(ranges_m, amplitudes, lam_m):
    assert ranges_m.ndim == 2 and amplitudes.shape == (ranges_m.shape[0],)
    phase = -4.0 * np.pi * ranges_m / lam_m
    return (amplitudes[:, None] * np.exp(1j * phase)).sum(axis=0)


def add_noise(signal, snr_db, reference_amplitude, rng):
    noise_power = reference_amplitude**2 / 10 ** (snr_db / 10)
    noise = rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)
    return signal + np.sqrt(noise_power / 2) * noise


def max_doppler_hz(ranges_m, t, lam_m):
    radial_speed = np.diff(ranges_m, axis=1) / np.diff(t)
    return float(np.max(np.abs(2 * radial_speed / lam_m)))


def check_no_aliasing(ranges_m, t, lam_m, prf_hz, name):
    """Fail loudly if any scatterer's Doppler exceeds +/- PRF/2."""
    fmax = max_doppler_hz(ranges_m, t, lam_m)
    if fmax >= prf_hz / 2:
        raise ValueError(
            f"{name}: max Doppler {fmax:.0f} Hz is above PRF/2 = {prf_hz / 2:.0f} Hz, "
            f"so the signature would alias. Increase the PRF to at least {2 * fmax:.0f} Hz.")
    return fmax


def check_body_doppler(t, speed_m_per_s, carrier_freq_hz, prf_hz):
    """Validation: a lone constant-speed point must peak at f = -2v/lambda."""
    lam = wavelength_m(carrier_freq_hz)
    r, a = point_ranges(t, 100.0, speed_m_per_s, 1.0)
    spec = np.fft.fftshift(np.abs(np.fft.fft(radar_return(r, a, lam))))
    freqs = np.fft.fftshift(np.fft.fftfreq(t.size, 1 / prf_hz))
    expected = float(doppler_hz(speed_m_per_s, carrier_freq_hz))
    measured = float(freqs[np.argmax(spec)])
    assert abs(measured - expected) <= prf_hz / t.size, (measured, expected)
    return measured, expected


def simulate_target(name, cfg, t=None, rng=None):
    """Return (signal, max_doppler_hz) for one target from the config."""
    radar = cfg["radar"]
    fn, key, amp_key = TARGETS[name]
    p = cfg[key]
    t = time_axis(radar) if t is None else t
    rng = np.random.default_rng(radar["seed"]) if rng is None else rng
    lam = wavelength_m(radar["carrier_freq_hz"])
    r, a = fn(t, p)
    fmax = check_no_aliasing(r, t, lam, radar["prf_hz"], name)
    sig = add_noise(radar_return(r, a, lam), radar["snr_db"], p[amp_key], rng)
    return sig, fmax


def spectrogram_db(signal, prf_hz, window_samples, overlap_fraction, dynamic_range_db):
    f, tt, Z = stft(signal, fs=prf_hz, window="hann", nperseg=window_samples,
                    noverlap=int(window_samples * overlap_fraction),
                    return_onesided=False, boundary=None)
    f, Z = np.fft.fftshift(f), np.fft.fftshift(Z, axes=0)
    p_db = 20 * np.log10(np.abs(Z) + 1e-12)
    p_db -= p_db.max()
    return f, tt, np.maximum(p_db, -dynamic_range_db)


def plot_spectrogram(ax, signal, prf_hz, carrier_freq_hz, window_samples,
                     overlap_fraction, dynamic_range_db, title, ylim_hz=None,
                     time_scale=1.0, time_label="Time (s)"):
    """Draw one spectrogram with a Doppler (Hz) axis and a speed (m/s) axis."""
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
    sec.set_ylabel("Radial speed (m/s)")
    return im
