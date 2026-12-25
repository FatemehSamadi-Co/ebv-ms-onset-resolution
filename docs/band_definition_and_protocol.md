# Band definition and simulation protocol (illustrative, uncalibrated)

Script: ebv_band_sim.py (Python 3, numpy/scipy). Master seed 20261224; study k uses SeedSequence(master).spawn(1000)[k]. 1000 studies per setting.

## Design (S0, pure null)
- 981 case-control sets (Brain 2026 case count); lead time to onset drawn from a gamma(shape 1.76, scale 6.24) truncated to 0.2-35 y (simulated quartiles about 5.1/8.8/14.6 y vs published median 9, IQR 4-14: approximate).
- 6 independent markers per study; per-set log2 ratio ~ N(0,1); no case-control difference at any lead.
- Estimator (replicating the described pipeline; span and CI method are NOT reported in the paper): local-linear Loess, tricube weights, span in {0.3, 0.5, 0.75}, evaluated on 59 grid points from 1 to 30 y before onset.

## Bands
- Pointwise: fit +/- 1.96 * sigma_hat * ||l_j||, where l_j is the smoother weight vector at grid point j and sigma_hat the residual SD.
- Simultaneous (sup-t): fit +/- c * sigma_hat * ||l_j||, where c is the 95% quantile of max_j |(L e)_j| / ||l_j||, e ~ N(0, I), 400 draws per study (mean c about 2.7-3.0).
- A "significant window" is any grid point where the band excludes 0; "window >= 2 y" is a contiguous run spanning at least 2 y.
- "First significant lead" (illustrative scenarios): start (largest lead) of the first contiguous positive significant run of at least 2 y under the simultaneous band.

## Illustrative scenarios (figure)
- True log2 difference ramps linearly from 0 at onset-of-difference T to amplitude a at lead 0.
- A cascade: T = 24/18/12/8 y, a = 0.9 for all four markers.
- B common onset: T = 24 y for all markers; a = 0.9/0.421/0.291/0.17, tuned (5 iterations of 100 studies) so median first-significant leads match A.
