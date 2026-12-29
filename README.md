<div align="center">

# MonsoonLink

**Keeping satellite laser links alive over Bangladesh, with a cloud forecast, a site planner and a radio backup**

[![tests](https://github.com/mahins32/monsoonlink-bangladesh/actions/workflows/tests.yml/badge.svg)](https://github.com/mahins32/monsoonlink-bangladesh/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.11%2B-257de0) ![PyTorch](https://img.shields.io/badge/forecast-PyTorch-d9601a) ![Data](https://img.shields.io/badge/data-6%20monsoons%2C%2053%2C826%20images-1b8a6b) ![License](https://img.shields.io/badge/code-MIT-666666)

[Report (PDF)](report/monsoonlink_report.pdf) · [Word](report/monsoonlink_report.docx) · [Results](results/) · [Quick start](#quick-start)

![Replay of one monsoon day: clouds, sites, laser links and radio](figures/replay.gif)

*5 July 2025, real clouds. The planner never sees the present sky, only an image that is 40 minutes old. When the laser fails, the radio in Gazipur fills in.*

</div>

A laser link brings far more data from a satellite to the ground than radio, but a cloud stops it. Bangladesh has four months of monsoon and is too small to put ground sites in another climate. MonsoonLink measures with six real monsoons how often such a link would work, and finds out what it takes to keep the connection alive.

## Main results

Six monsoons (June to September of 2020, 2021, 2022, 2024, 2025 and 2026), each one tested with networks and sites that were chosen without it. Eight sites, two laser links:

| Share of the monsoon | Two fixed sites, no forecast | Two planned links |
| --- | ---: | ---: |
| Laser works, as the satellite sees it | 69.6% | 90.8% |
| **Laser works, hidden low cloud included** | 58.2% | **81.9%** |
| Laser or radio works, radio always ready | 99.7% | 99.8% |
| **Radio time needed for a 95% connection** | 89% | **41%** |
| Data per day at 10 Gbit/s laser, 1 Gbit/s radio | 67 TB | 90 TB |

- **The satellite misses low cloud.** Observers on the ground still see low cloud over 31% of the sky when the satellite calls the laser path free. It blocks about 21% of these paths (37,421 pairs of a path and a report).
- **Trusting the satellite breaks the promise.** An operator who does so promises a 95% connection and delivers 86.9%. One correction number from old weather reports makes the promise hold (94.9% in the monsoons with ground reports).
- **The network helps, but by little.** It beats boosted trees and moving clouds in every monsoon at every lead time. Together with the trees it gains 0.8 points over moving clouds. Links that can move bring far more.
- **Perfect foresight would reach 88.5%.** The rest is monsoon, and only the radio can fill it.

![Laser service of every method](figures/methods.png)

![Radio time that a target needs, and the promise of the operator](figures/booking.png)

## How it works

![System model: sites, hidden low cloud, timing, method and network](figures/system_model.png)

1. **Follow the beam.** The laser rises at 47 degrees and the weather satellite sees the clouds from the side. The path model computes where the beam meets each cloud.
2. **Forecast by looking upstream.** A network of 276,523 weights reads the cloud maps at the site and at the points from which its next clouds arrive. All places share the same weights, so it can be asked about any point in the country.
3. **Correct for hidden cloud.** Reports of weather observers tell how much of a "free" path is lost to low cloud that the satellite misses.
4. **Plan.** Every 20 minutes a planner picks the sites for one or two laser links. A move costs 2 minutes.
5. **Book the radio** for the slots in which the laser is expected to fall short. The 20 GHz radio link has its own weather: real hourly rain with the ITU-R rain models.

## The cloud that the satellite cannot see

![Low cloud seen from the ground](figures/low_cloud.png)

The satellite image cannot foresee this cloud at a new place, and neither can the weather model. The last report from the ground can, in part. A real station needs an eye on the ground, for example a sky camera.

## Where the sites can stand

![Sites and flood map](figures/sites.png)

A town stays on the list when a flood that comes once in 100 years is at most 1 m deep there and a power line and a main road pass within 5 km. Twenty of 36 towns pass.

## Quick start

```bash
git clone https://github.com/mahins32/monsoonlink-bangladesh.git
cd monsoonlink-bangladesh
pip install numpy scipy

python replay.py                 # plans all six monsoons again in about 40 seconds, no download
python replay.py --limit 0.9     # book the radio only when the laser is expected to work less than 90%
```

Open `demo/index.html` in a browser for the interactive map. It needs no server and no internet.

<details>
<summary><b>Run everything from the raw data</b></summary>

No account, no payment and no graphics card are needed. The clouds take about 12 GB on disk. Training one network takes about 25 minutes on two processor cores.

```bash
pip install -r requirements.txt
python download.py clouds weather reanalysis ground maps
python build_paths.py            # follows every beam through every image
python ground.py                 # tables of the observer reports and rain gauges
python site_facts.py             # flood, power and road at every town
./run_all.sh                     # six networks, each tested on a monsoon it never saw
python -m pytest                 # 17 tests
```

</details>

Ask the path model about your own site:

```python
from monsoonlink import geometry as G, clouds as C

elevation, azimuth = G.elevation_azimuth(23.78, 90.38, G.BSAT)     # Dhaka to 119.1 degrees east
row, col = G.path_pixels(23.78, 90.38, 12.0)                       # where the beam is at 12 km height
C.hidden_share(3 / 8, elevation)                                   # chance that low cloud over 3/8 of the sky blocks it
```

## Repository

| Path | Contents |
| --- | --- |
| `monsoonlink/` | geometry, cloud loss, forecast network, planner, radio |
| `download.py`, `build_paths.py`, `pack.py`, `features.py` | from the public archives to the tables |
| `ground.py`, `low_cloud.py`, `low_cloud_pairs.py`, `consistency.py`, `rain_check.py` | low cloud and rain seen from the ground |
| `train.py`, `baselines.py` | the network and the simpler forecasts |
| `evaluate.py`, `summarize.py`, `skill.py`, `booking.py`, `ablation.py`, `stress.py` | tests and tables |
| `replay.py`, `data/replay.npz` | repeats the main result without a download |
| `run_all.sh`, `make_figures.py`, `make_diagram.py`, `make_demo.py` | the whole chain, all figures and the map |
| `demo/` | interactive map |
| `results/` | trained networks and all numbers |
| `figures/system_model.drawio` | editable diagram, opens in [draw.io](https://app.diagrams.net) |
| `report/` | the full report with equations, proofs and references |

## Limits

- No laser terminal was used. This is a study of what the sky and the ground would allow.
- The share of paths that low cloud blocks comes from observer reports and a published formula for slanted paths. If low cloud blocked as many paths as it covers sky, two planned links would work 75.9% of the time.
- Reports are missing in 2021, 2022 and 2026. There the hidden cloud is a mean from other times.
- The settings of the method were fixed with 2021. Without that year the main number is 81.1%.
- Rain comes from ERA5. Its amount agrees with rain gauges, its timing only loosely.

More in Section 9 of the [report](report/monsoonlink_report.pdf).

## Data and thanks

Cloud images, forecasts and ground reports are open data of NOAA. Rain comes from ERA5 of the Copernicus Climate Change Service. Flood, power and road maps come from an [open data kit for Bangladesh](https://doi.org/10.5281/zenodo.23265234). Details and licences are in [data/README.md](data/README.md).

## Author

**Saiful Mahin**, Undergraduate student, Department of Electrical and Electronic Engineering, University of Asia Pacific, Dhaka, Bangladesh

This project continues [Monsoon-Aware Laser Ground Stations](https://github.com/mahins32/monsoon-aware-optical-ground-stations). Other projects: [power floor for safe optical links](https://github.com/mahins32/fso-safe-power-floor) · [risk-controlled modulation](https://github.com/mahins32/fso-risk-controlled-modulation) · [broken mirror finder](https://github.com/mahins32/optical-irs-fault-finder)

Code: MIT License
