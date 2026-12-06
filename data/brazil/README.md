# Brazilian four-subsystem hydrothermal data

From the `hydro_thermal` example of MSPPy (https://github.com/lingquant/msppy), distributed under the BSD 3-Clause
license. Files are unchanged. `hist_*.csv` hold the 1931-2013 monthly inflow record of each subsystem; the other
files hold storage and hydro bounds, demand, thermal plants, deficit tiers and exchange limits and costs.
`src/rlsddp/brazil.py` loads them and fits the two-regime inflow model used in Experiment B.
