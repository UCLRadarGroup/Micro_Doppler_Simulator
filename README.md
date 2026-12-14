# Micro_Doppler_Simulator

Example scripts and Jupyter notebooks that show the micro-Doppler signatures of drones, birds and walking people, from the UCL Radar Group. Made for the IEEE AESS drone sensing workshop.

![Simulated micro-Doppler signatures](figures/microdoppler_drone_bird_person.png)

> These are outputs of a simplified point-scatterer simulation for teaching, not measured radar data. The shapes of the signatures are qualitatively representative; the signal levels and geometry are approximate.

## Notebooks

| Notebook | What it covers | Run online |
|---|---|---|
| [1. Radar basics](notebooks/01_radar_basics.ipynb) | Range from echo delay, Doppler shift, and a first micro-Doppler example | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UCLRadarGroup/Micro_Doppler_Simulator/blob/main/notebooks/01_radar_basics.ipynb) |
| [2. Drone, bird or person?](notebooks/02_drone_bird_person.ipynb) | How the models are built, the three signatures side by side, basic vs advanced bird, a flock, and blade flashes vs HERM lines | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UCLRadarGroup/Micro_Doppler_Simulator/blob/main/notebooks/02_drone_bird_person.ipynb) |
| [3. Explore the parameters](notebooks/03_explore_parameters.ipynb) | Frequency band, rotor speed, spectrogram window length and bird flight behaviour | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UCLRadarGroup/Micro_Doppler_Simulator/blob/main/notebooks/03_explore_parameters.ipynb) |
| [4. Range-time intensity](notebooks/04_range_time_intensity.ipynb) | X-band RTI of the drone, bird and person at typical speeds and representative RCS, echo fluctuation, non-linear flight (stop-and-go drone, circling bird), ground clutter and MTI | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UCLRadarGroup/Micro_Doppler_Simulator/blob/main/notebooks/04_range_time_intensity.ipynb) |

The quickest way to try them is the **Open in Colab** buttons: nothing to install, just a Google account.

## The model

Each target is a set of point scatterers whose positions change over time. The radar return is

$$s(t) = \sum_k a_k \, e^{j\phi_k} \, e^{-j 4\pi r_k(t)/\lambda} + \text{noise}$$

where $r_k(t)$ is the range to scatterer $k$. A spectrogram (short-time Fourier transform) of $s(t)$ shows the micro-Doppler signature.

- **Geometry**: an X-band (10 GHz) radar on the ground; each target starts 100 m away and comes straight towards it. Positive Doppler means closing.
- **Drone**: body plus 4 rotors with 2 blades each, about 98 to 104 revolutions per second, with rotor speeds that wander slightly as a flight controller adjusts them. Blades are modelled as smooth, specular lines.
- **Bird (basic)**: body plus two wings flapping up and down 5 times a second.
- **Bird (advanced)**: the same bird with flap-glide flight, a two-part wing (upper arm and forearm), a slower downstroke with the forearm swept back on the upstroke, a bobbing body, and small random changes in flap rate, flap size and speed.
- **Bird flock**: five advanced birds with different positions, speeds and flap rates.
- **Person**: one point per body segment (torso, head, thighs, shins, feet, upper arms, forearms, hands). Each foot stays on the ground during stance and swings forward at up to about four times the walking speed; the knees follow from the hip and ankle positions, and the arms swing opposite to the legs.

Wings are modelled as rough (diffuse) surfaces, and blade points are kept less than a quarter wavelength apart, so the results do not depend on how many points are used.

The diagrams below are drawn from the same position functions the simulation uses.

![Drone model geometry](figures/drone_model_geometry.png)

![Bird model geometry](figures/bird_model_geometry.png)

![Walking person model geometry](figures/person_model_geometry.png)

### Example outputs

![Range-time intensity of the three targets](figures/rti_drone_bird_person.png)

Range-time intensity at X-band with 1 m range resolution: drone 8 m/s and about 0.02 m², bird 12 m/s and about 0.003 m², person 1.4 m/s and about 1 m² (representative values; real RCS varies widely with aspect, size and species). In range alone the drone and bird look alike; the micro-Doppler signatures below tell them apart.

![Ground clutter before and after MTI](figures/rti_clutter_mti.png)

With ground clutter, the drone and bird are hidden until a 3-pulse MTI canceller removes the stationary echoes.

![Hovering drone with clutter, before and after MTI](figures/drone_hover_mti.png)

A drone that stops to hover has no body Doppler, so MTI removes its body along with the clutter, but the HERM lines from its spinning blades remain.

![Basic vs advanced bird model](figures/bird_basic_vs_advanced.png)

![One bird vs a flock of five](figures/bird_flock.png)

![Blade flashes vs HERM lines](figures/blade_flashes_vs_herm_lines.png)

A short spectrogram window shows individual blade flashes; a long one shows HERM lines. For $N$ blades at $f_{rot}$ revolutions per second the HERM lines are spaced by $N f_{rot}$; the flash rate is $N f_{rot}$ for an even number of blades and $2 N f_{rot}$ for an odd number.

All the physical settings are in `default_config()` in [`microdoppler.py`](microdoppler.py). The code warns (`AliasingWarning`) if the PRF is too low for a signature, so the wrapping can be seen, and stops with an error if a spectrogram window is longer than the signal. Notebook 1 checks that a single moving point gives the expected Doppler shift.

## Further reading

See [LITERATURE.md](LITERATURE.md) for a selected list of publications on drone and bird micro-Doppler, from the foundations to recent work on classification.

## Run it on your own computer

```bash
git clone https://github.com/UCLRadarGroup/Micro_Doppler_Simulator.git
cd Micro_Doppler_Simulator
python -m pip install -r requirements.txt
jupyter notebook notebooks
```

Or open the folder in VS Code with the Python and Jupyter extensions installed.

Tested with Python 3.13, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2.

## Version history

- **v6**: aliasing now gives a warning instead of an error, and notebook 3 shows what a too-low PRF does to a drone signature (Doppler wrapping).
- **v5**: non-linear flight paths (stop-and-go drone, circling bird) shown in range and Doppler; ground clutter with MTI (3-pulse canceller) and a zero-Doppler clutter notch, including a hovering drone that MTI misses but blade micro-Doppler still reveals.
- **v4**: new notebook 4 with X-band range-time intensity (RTI) plots of the drone, bird and person at typical speeds with representative RCS, echo fluctuation along each track, and all three in one scene.
- **v3**: walking person rebuilt from body segments (feet still during stance, knees, arms swinging opposite to the legs), so the arm and leg traces appear clearly; person model diagram; the drone in the main comparison now shows HERM lines (long window, rotor speeds closer together, as when hovering).
- **v2**: corrected scatterer models (no false flashes from point spacing; rough wings), consistent sign convention (positive = closing), advanced bird and flock, rotor speed variation, blade flashes vs HERM lines, drone and bird model diagrams, literature list, and fixes from an independent review.
- **v1**: first release for the workshop.
