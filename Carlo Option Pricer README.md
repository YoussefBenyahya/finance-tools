# Monte Carlo Option Pricer

Prices European calls and puts by Monte Carlo (geometric Brownian motion under
the risk-neutral measure, with a continuous dividend yield) and checks the
results against Black-Scholes.

- three estimators: plain, antithetic variates, control variate (discounted S_T)
- greeks: closed form (delta, gamma, vega, theta, rho) and Monte Carlo
  (pathwise delta and vega, finite-difference gamma with common random numbers)
- implied volatility solver, put-call parity check
- plots: convergence of the three estimators, greeks against the spot

Stack: Python, NumPy, SciPy, Matplotlib.

    pip install -r requirements.txt
    python monte_carlo_option_pricer.py

Possible extensions: Asian and barrier options (path-dependent, no closed form),
stochastic volatility (Heston), Longstaff-Schwartz for American options.
