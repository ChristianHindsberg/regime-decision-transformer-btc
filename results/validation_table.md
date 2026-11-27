## Validation 2023-01-08 to 2024-06-30 (selected checkpoint)

| Policy | Seeds | Sharpe | 90% CI | Sharpe before costs | Ann. return % | Max DD % | Turnover/yr | Changes/yr | Long/short/flat % | Corr. B&H | Degenerate | No valid val. policy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Buy-and-hold | - | 2.08 | - | 2.08 | 142.4 | -20.1 | 0.7 | 0.7 | 100/0/0 | 1.00 | 1/1 | - |
| Flat | - | n/a | - | n/a | 0.0 | 0.0 | 0.0 | 0.0 | 0/0/100 | n/a | 1/1 | - |
| Momentum 24h, hourly | - | -2.19 | - | -0.30 | -69.4 | -86.8 | 1863.7 | 932.8 | 53/47/0 | 0.19 | 0/1 | - |
| Momentum 24h, daily | - | -0.46 | - | -0.05 | -28.9 | -62.6 | 400.9 | 200.8 | 51/48/0 | 0.14 | 0/1 | - |
| Momentum 168h, hourly | - | 0.21 | - | 0.73 | -1.6 | -36.5 | 505.0 | 252.8 | 54/44/1 | 0.18 | 0/1 | - |
| Momentum 168h, daily | - | -0.27 | - | -0.13 | -21.4 | -44.9 | 129.1 | 64.9 | 53/46/1 | 0.09 | 0/1 | - |
| Ridge 24h, hourly | - | -0.72 | - | 0.19 | -18.9 | -39.9 | 449.5 | 449.5 | 5/11/84 | -0.17 | 0/1 | - |
| Ridge 24h, daily | - | 0.73 | - | 0.93 | 14.9 | -19.0 | 90.6 | 89.2 | 5/12/83 | -0.18 | 0/1 | - |
| Regime rule | - | 1.27 | - | 1.45 | 65.8 | -36.7 | 167.0 | 83.8 | 84/16/0 | 0.73 | 0/1 | - |
| DT, no regime | 0,1,2,3,4 | 1.56 ± 1.07 | - | n/a | 105.5 ± 73.6 | -30.2 ± 14.5 | 16.8 ± 23.7 | 11.9 ± 18.2 | 82/16/1 | 0.66 ± 0.48 | 3/5 | 3/5 |
| DT, shifted regime | 0,1,2,3,4 | 0.60 ± 1.29 | - | n/a | 41.7 ± 67.8 | -32.5 ± 9.6 | 23.7 ± 19.0 | 18.5 ± 14.1 | 53/10/37 | 0.33 ± 0.48 | 1/5 | 1/5 |
| RC-DT | 0,1,2,3,4 | 0.45 ± 1.22 | - | n/a | 31.1 ± 67.3 | -35.2 ± 14.8 | 25.4 ± 21.7 | 21.2 ± 18.1 | 40/17/42 | 0.18 ± 0.60 | 1/5 | 1/5 |
| DT, no past actions | 0,1,2,3,4 | 0.28 ± 0.72 | - | n/a | 5.6 ± 28.4 | -43.3 ± 8.6 | 1169.0 ± 486.7 | 702.1 ± 183.4 | 79/15/6 | 0.59 ± 0.36 | 0/5 | 0/5 |
| DT, shifted regime, no past actions | 0,1,2,3,4 | 0.22 ± 0.34 | - | 1.87 ± 0.57 | -0.6 ± 15.7 | -47.3 ± 14.7 | 1517.8 ± 734.0 | 817.0 ± 289.4 | 73/18/9 | 0.52 ± 0.20 | 0/5 | 0/5 |
| RC-DT, no past actions | 0,1,2,3,4 | 0.26 ± 0.76 | - | 1.88 ± 0.41 | 6.4 ± 39.9 | -48.7 ± 11.3 | 1529.2 ± 586.2 | 765.2 ± 293.3 | 75/25/0 | 0.59 ± 0.19 | 0/5 | 0/5 |

Daily equity, Sharpe x sqrt(365), 5 bps per side unless marked before costs, no funding cost. Mean ± std over the listed seeds. Turnover counts a long-to-short flip as 2; changes counts it as 1. No valid val. policy: runs where every validation candidate was degenerate, so selection fell back to the best degenerate one. Before-cost Sharpe on validation is only stored by runs made after it was added; older runs show n/a.
