## Test 2024-07-08 to 2026-04-30

| Policy | Seeds | Sharpe | 90% CI | Sharpe before costs | Ann. return % | Max DD % | Turnover/yr | Changes/yr | Long/short/flat % | Corr. B&H | Degenerate | No valid val. policy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Buy-and-hold | - | 0.62 | -0.52 to 1.81 | 0.62 | 19.7 | -49.5 | 0.6 | 0.6 | 100/0/0 | 1.00 | 1/1 | - |
| Flat | - | n/a | - | n/a | 0.0 | 0.0 | 0.0 | 0.0 | 0/0/100 | n/a | 1/1 | - |
| Momentum 24h, hourly | - | -2.31 | -3.49 to -1.16 | -0.54 | -69.8 | -89.4 | 1705.5 | 853.0 | 51/48/0 | 0.00 | 0/1 | - |
| Momentum 24h, daily | - | -0.28 | -1.42 to 0.88 | 0.11 | -21.3 | -51.5 | 367.8 | 184.2 | 51/49/0 | -0.19 | 0/1 | - |
| Momentum 168h, hourly | - | -0.91 | -2.09 to 0.23 | -0.21 | -42.3 | -74.6 | 676.6 | 338.6 | 54/45/1 | -0.15 | 0/1 | - |
| Momentum 168h, daily | - | -0.50 | -1.67 to 0.65 | -0.36 | -29.1 | -64.7 | 134.0 | 67.3 | 54/45/1 | -0.15 | 0/1 | - |
| Ridge 24h, hourly | - | -0.70 | -1.64 to 0.35 | 0.29 | -13.2 | -28.7 | 354.0 | 354.0 | 3/10/87 | -0.24 | 0/1 | - |
| Ridge 24h, daily | - | -0.15 | -1.30 to 1.01 | 0.07 | -4.6 | -20.9 | 84.9 | 82.7 | 3/11/86 | -0.10 | 0/1 | - |
| Regime rule | - | -0.94 | -2.26 to 0.43 | -0.70 | -43.3 | -65.8 | 239.9 | 120.2 | 70/30/0 | 0.07 | 0/1 | - |
| DT, no regime | 0,1,2,3,4 | 0.31 ± 0.61 | -0.61 to 1.27 | 0.32 ± 0.59 | 7.3 ± 24.2 | -52.8 ± 8.0 | 9.2 ± 16.3 | 7.6 ± 14.3 | 85/14/2 | 0.80 ± 0.37 | 5/5 | 3/5 |
| DT, no regime, valid runs only | 1,4 | -0.14 ± 0.90 | -0.98 to 0.72 | -0.11 ± 0.87 | -11.3 ± 34.5 | -57.8 ± 13.3 | 22.1 ± 22.6 | 18.2 ± 21.1 | 61/35/4 | 0.49 ± 0.49 | 2/2 | - |
| DT, shifted regime | 0,1,2,3,4 | -0.19 ± 0.52 | -0.73 to 0.44 | -0.16 ± 0.50 | -8.4 ± 19.4 | -44.3 ± 13.2 | 14.7 ± 11.0 | 11.5 ± 8.4 | 51/8/41 | 0.45 ± 0.45 | 4/5 | 1/5 |
| DT, shifted regime, valid runs only | 0,2,3,4 | -0.39 ± 0.29 | -0.86 to 0.16 | -0.36 ± 0.29 | -15.4 ± 13.3 | -43.0 ± 14.9 | 18.2 ± 8.8 | 14.2 ± 6.6 | 38/10/51 | 0.31 ± 0.38 | 3/4 | - |
| RC-DT | 0,1,2,3,4 | -0.23 ± 0.76 | -0.83 to 0.39 | -0.20 ± 0.75 | -6.1 ± 19.3 | -46.0 ± 9.7 | 14.0 ± 10.3 | 12.1 ± 8.4 | 38/14/48 | 0.25 ± 0.61 | 3/5 | 1/5 |
| RC-DT, valid runs only | 0,2,3,4 | -0.44 ± 0.69 | -1.10 to 0.25 | -0.40 ± 0.69 | -12.5 ± 14.8 | -45.2 ± 11.0 | 17.4 ± 8.2 | 15.0 ± 6.2 | 22/18/60 | 0.06 ± 0.51 | 2/4 | - |
| DT, no past actions | 0,1,2,3,4 | -0.62 ± 0.55 | -1.38 to 0.16 | 0.91 ± 0.37 | -28.8 ± 14.6 | -63.1 ± 10.1 | 1337.1 ± 460.5 | 803.8 ± 123.5 | 76/17/6 | 0.57 ± 0.27 | 0/5 | 0/5 |
| DT, shifted regime, no past actions | 0,1,2,3,4 | -1.59 ± 1.04 | -2.34 to -0.84 | 0.29 ± 0.73 | -52.2 ± 25.1 | -79.2 ± 15.1 | 1756.5 ± 719.9 | 947.4 ± 248.9 | 73/19/8 | 0.54 ± 0.23 | 0/5 | 0/5 |
| RC-DT, no past actions | 0,1,2,3,4 | -1.76 ± 0.68 | -2.59 to -0.92 | 0.07 ± 0.56 | -60.0 ± 11.6 | -81.4 ± 9.1 | 1761.3 ± 452.7 | 880.9 ± 226.4 | 68/32/0 | 0.35 ± 0.16 | 0/5 | 0/5 |

## Paired bootstrap of test Sharpe differences

| Comparison | 90% CI | Share of resamples <= 0 |
|---|---|---|
| RC-DT minus DT, no regime | -1.32 to 0.26 | 0.87 |
| RC-DT minus DT, shifted regime | -0.62 to 0.52 | 0.55 |
| DT, no past actions minus DT, no regime | -1.46 to -0.46 | 1.00 |
| RC-DT, no past actions minus DT, no past actions | -2.09 to -0.27 | 0.99 |
| RC-DT, no past actions minus DT, shifted regime, no past actions | -0.97 to 0.58 | 0.62 |
| RC-DT, no past actions, before costs minus DT, no past actions, before costs | -1.78 to 0.04 | 0.94 |
| RC-DT, no past actions, before costs minus DT, shifted regime, no past actions, before costs | -0.99 to 0.53 | 0.67 |
| DT, no past actions, before costs minus Buy-and-hold | -0.31 to 0.84 | 0.20 |
| DT, shifted regime, no past actions, before costs minus Buy-and-hold | -1.13 to 0.41 | 0.78 |
| RC-DT, no past actions, before costs minus Buy-and-hold | -1.77 to 0.65 | 0.78 |
| Momentum 24h, hourly minus Buy-and-hold | -4.66 to -1.25 | 1.00 |
| Momentum 24h, daily minus Buy-and-hold | -2.58 to 0.76 | 0.81 |
| Momentum 168h, hourly minus Buy-and-hold | -3.15 to 0.08 | 0.94 |
| Momentum 168h, daily minus Buy-and-hold | -2.84 to 0.57 | 0.86 |
| Ridge 24h, hourly minus Buy-and-hold | -3.00 to 0.30 | 0.91 |
| Ridge 24h, daily minus Buy-and-hold | -2.73 to 1.05 | 0.75 |
| Regime rule minus Buy-and-hold | -3.14 to 0.05 | 0.95 |
| DT, no regime minus Buy-and-hold | -0.66 to 0.01 | 0.94 |
| DT, shifted regime minus Buy-and-hold | -1.57 to -0.03 | 0.96 |
| RC-DT minus Buy-and-hold | -1.86 to 0.13 | 0.92 |
| DT, no past actions minus Buy-and-hold | -1.85 to -0.71 | 1.00 |
| DT, shifted regime, no past actions minus Buy-and-hold | -3.05 to -1.40 | 1.00 |
| RC-DT, no past actions minus Buy-and-hold | -3.59 to -1.22 | 1.00 |

Daily equity, Sharpe x sqrt(365), 5 bps per side unless marked before costs, no funding cost. Mean ± std over the listed seeds. Turnover counts a long-to-short flip as 2; changes counts it as 1. No valid val. policy: runs where every validation candidate was degenerate, so selection fell back to the best degenerate one. 90% CI: circular block bootstrap over test days (20-day blocks, 2000 resamples) of the mean Sharpe over seeds. It holds the trained models fixed, so it covers market-path noise, not seed noise.
