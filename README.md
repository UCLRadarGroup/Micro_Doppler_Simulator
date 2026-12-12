# Micro_Doppler_Simulator

Example scripts and Jupyter notebooks that show the micro-Doppler signatures of drones, birds and walking people, from the UCL Radar Group. Made for the IEEE AESS drone sensing workshop.

![Simulated micro-Doppler signatures](figures/microdoppler_drone_bird_person.png)

> These are outputs of a simplified point-scatterer simulation for teaching. The shapes of the signatures are realistic; the signal levels and geometry are approximate. They are not measured data.

## Notebooks

| Notebook | What it covers | Run online |
|---|---|---|
| [1. Radar basics](notebooks/01_radar_basics.ipynb) | Range from echo delay, Doppler shift, and a first micro-Doppler example | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UCLRadarGroup/Micro_Doppler_Simulator/blob/main/notebooks/01_radar_basics.ipynb) |
| [2. Drone, bird or person?](notebooks/02_drone_bird_person.ipynb) | The three signatures side by side, basic vs advanced bird, and blade flashes from one rotor | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UCLRadarGroup/Micro_Doppler_Simulator/blob/main/notebooks/02_drone_bird_person.ipynb) |
| [3. Explore the parameters](notebooks/03_explore_parameters.ipynb) | Frequency band, rotor speed, spectrogram window length and bird flight behaviour | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UCLRadarGroup/Micro_Doppler_Simulator/blob/main/notebooks/03_explore_parameters.ipynb) |

The quickest way to try them is the **Open in Colab** buttons: nothing to install, just a Google account.

## The model

Each target is a set of point scatterers whose positions change over time. The radar return is

$$s(t) = \sum_k a_k \, e^{-j 4\pi r_k(t)/\lambda} + \text{noise}$$

where $r_k(t)$ is the range to scatterer $k$. A spectrogram (short-time Fourier transform) of $s(t)$ shows the micro-Doppler signature.

- **Drone**: body plus 4 rotors with 2 blades each, about 100 revolutions per second
- **Bird (basic)**: body plus two wings flapping 4 times a second
- **Bird (advanced)**: flap-glide flight, a two-part wing (upper arm and forearm), a slower downstroke with the forearm swept back on the upstroke, and small random changes in flap rate, flap size and speed
- **Person**: torso plus legs and arms swinging once per stride

![Basic vs advanced bird model](figures/bird_basic_vs_advanced.png)

All the physical settings are in `default_config()` in [`microdoppler.py`](microdoppler.py). The code checks that a single moving point gives the expected Doppler shift, and stops with an error if a setting would make the signature alias.

## Run it on your own computer

```bash
git clone https://github.com/UCLRadarGroup/Micro_Doppler_Simulator.git
cd Micro_Doppler_Simulator
python -m pip install -r requirements.txt
jupyter notebook notebooks
```

Or open the folder in VS Code with the Python and Jupyter extensions installed.

Tested with Python 3.13, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2.
