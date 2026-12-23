# Inflow data

No raw SCADA is shipped (the paper does not redistribute it). By default the 2021/2022/2023 inflow series are
**synthetic**, generated from the per-year Weibull / wind-rose parameters in `configs/default.yaml -> inflow.years`.

To use your own 10-minute statistics, create a CSV with the columns

| column | unit | meaning |
|---|---|---|
| `ws` | m/s | 10-min mean wind speed at hub height |
| `wd` | deg | 10-min mean wind direction (direction the wind comes FROM, 0 = N, 270 = W) |
| `ti` | – | turbulence intensity, e.g. 0.08 |

and run `python scripts/run_experiments.py --inflow-csv data/my_inflow.csv ...`. `data/example_inflow.csv` shows the format.
