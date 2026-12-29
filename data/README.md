# Data

| File | Contents | Source |
| --- | --- | --- |
| `replay.npz` | For six monsoons and the eight sites chosen without each of them: the forecast chance of a blocked path (`chance`: own link unknown or known, slot, lead time, site), the cloud loss of the path in 0.1 dB (`loss`, 255: no image), the share of the path blocked by hidden low cloud (`low`) and the share of time the radio works in the rain (`radio`). Stored as whole numbers: `chance` × 250, `low` × 1000, `radio` × 10000 | computed by this project from the archives below |
| `bangladesh.json` | outline of Bangladesh, simplified | open data kit for Bangladesh, see below |
| `borders.json` | borders of the region | Natural Earth, public domain |

`download.py` fetches the raw data. No account, request or payment is needed.

- Cloud mask, cloud height and optical depth of Himawari-8 and Himawari-9: [NOAA Himawari open data](https://registry.opendata.aws/noaa-himawari/)
- Weather forecasts: [NOAA GFS open data](https://registry.opendata.aws/noaa-gfs-bdp-pds/)
- Reports of weather observers: [NOAA Integrated Surface Database](https://registry.opendata.aws/noaa-isd/)
- Hourly rain of the ERA5 reanalysis: Copernicus Climate Change Service, read from the [public ARCO-ERA5 copy](https://github.com/google-research/arco-era5) at Google Cloud. Contains modified Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is responsible for any use of it.
- Flood depth, power lines and roads: [Infrastructure Climate Resilience Assessment Data Starter Kit for Bangladesh](https://doi.org/10.5281/zenodo.23265234), CC BY-SA 4.0. It contains river flood maps of the Joint Research Centre, coastal flood maps of the Aqueduct project, power lines of the Gridfinder project and roads of OpenStreetMap (© OpenStreetMap contributors).
