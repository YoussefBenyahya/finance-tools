import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import brentq


def d1_d2(S0, K, T, r, sigma, q=0.0):
    d1 = (np.log(S0 / K) + (r - q + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def black_scholes(S0, K, T, r, sigma, kind="call", q=0.0):
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    if kind == "call":
        return S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)


def bs_greeks(S0, K, T, r, sigma, kind="call", q=0.0):
    d1, d2 = d1_d2(S0, K, T, r, sigma, q)
    sign = 1 if kind == "call" else -1
    pdf = norm.pdf(d1)
    return {
        "delta": sign * np.exp(-q * T) * norm.cdf(sign * d1),
        "gamma": np.exp(-q * T) * pdf / (S0 * sigma * np.sqrt(T)),
        "vega": S0 * np.exp(-q * T) * pdf * np.sqrt(T),               # per 1.00 of vol
        "theta": (-S0 * np.exp(-q * T) * pdf * sigma / (2 * np.sqrt(T))
                  - sign * r * K * np.exp(-r * T) * norm.cdf(sign * d2)
                  + sign * q * S0 * np.exp(-q * T) * norm.cdf(sign * d1)),   # per year
        "rho": sign * K * T * np.exp(-r * T) * norm.cdf(sign * d2),
    }


def implied_vol(price, S0, K, T, r, kind="call", q=0.0):
    f = lambda s: black_scholes(S0, K, T, r, s, kind, q) - price
    return brentq(f, 1e-4, 5.0)


def terminal_prices(S0, T, r, sigma, q, z):
    # exact solution of the GBM at maturity: one step is enough for a
    # European payoff, no need to simulate the whole path
    return S0 * np.exp((r - q - sigma**2 / 2) * T + sigma * np.sqrt(T) * z)


def payoff(ST, K, kind):
    return np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)


def monte_carlo(S0, K, T, r, sigma, kind="call", q=0.0, n=100_000, method="plain", seed=None):
    """method: 'plain', 'antithetic' or 'control' (S_T as control variate)"""
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)

    if method == "antithetic":
        z = rng.standard_normal(n // 2)
        x = 0.5 * (disc * payoff(terminal_prices(S0, T, r, sigma, q, z), K, kind)
                   + disc * payoff(terminal_prices(S0, T, r, sigma, q, -z), K, kind))
    else:
        z = rng.standard_normal(n)
        ST = terminal_prices(S0, T, r, sigma, q, z)
        x = disc * payoff(ST, K, kind)
        if method == "control":
            # discounted S_T has a known expectation: S0 * exp(-qT)
            y = disc * ST
            beta = np.cov(x, y)[0, 1] / y.var(ddof=1)
            x = x - beta * (y - S0 * np.exp(-q * T))

    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def mc_greeks(S0, K, T, r, sigma, kind="call", q=0.0, n=500_000, seed=None):
    """Delta and vega by the pathwise method, gamma by finite differences
    with the same random numbers (otherwise the noise swamps the result)."""
    z = np.random.default_rng(seed).standard_normal(n)
    disc = np.exp(-r * T)
    ST = terminal_prices(S0, T, r, sigma, q, z)
    sign = 1 if kind == "call" else -1
    in_money = (ST > K) if kind == "call" else (ST < K)

    delta = sign * disc * np.mean(in_money * ST / S0)
    dST_dsigma = ST * (np.sqrt(T) * z - sigma * T)
    vega = sign * disc * np.mean(in_money * dST_dsigma)

    h = 0.01 * S0
    up = payoff(terminal_prices(S0 + h, T, r, sigma, q, z), K, kind).mean()
    mid = payoff(ST, K, kind).mean()
    down = payoff(terminal_prices(S0 - h, T, r, sigma, q, z), K, kind).mean()
    gamma = disc * (up - 2 * mid + down) / h**2
    return {"delta": delta, "gamma": gamma, "vega": vega}


def compare(S0, K, T, r, sigma, q=0.0, n=1_000_000):
    print(f"S0={S0}  K={K}  T={T}  r={r}  sigma={sigma}  q={q}  ({n:,} simulations)")
    for kind in ("call", "put"):
        bs = black_scholes(S0, K, T, r, sigma, kind, q)
        for i, method in enumerate(("plain", "antithetic", "control")):
            mc, se = monte_carlo(S0, K, T, r, sigma, kind, q, n, method, seed=10 + i)
            print(f"  {kind:4s} {method:10s} BS={bs:.4f}  MC={mc:.4f}  std err={se:.5f}  gap={(mc - bs) / se:+.2f} se")
    print()


def compare_greeks(S0, K, T, r, sigma, q=0.0):
    print("Greeks of the call: closed form vs Monte Carlo")
    exact = bs_greeks(S0, K, T, r, sigma, "call", q)
    approx = mc_greeks(S0, K, T, r, sigma, "call", q, seed=2)
    for g in ("delta", "gamma", "vega"):
        print(f"  {g:6s} BS={exact[g]:9.5f}   MC={approx[g]:9.5f}")
    print(f"  theta  BS={exact['theta']:9.5f}   rho BS={exact['rho']:.5f}   (closed form only)\n")


def plot_convergence(S0, K, T, r, sigma, q=0.0):
    bs = black_scholes(S0, K, T, r, sigma, "call", q)
    sizes = np.logspace(2.5, 6, 20).astype(int)
    plt.figure(figsize=(9, 5.5))
    for method in ("plain", "antithetic", "control"):
        # average a few runs, a single run is too noisy to read
        err = [np.mean([abs(monte_carlo(S0, K, T, r, sigma, "call", q, n, method, seed=s)[0] - bs)
                        for s in range(20)]) for n in sizes]
        plt.loglog(sizes, err, "o-", label=method, markersize=4)
    plt.xlabel("Number of simulations")
    plt.ylabel("Mean absolute error vs Black-Scholes")
    plt.title("Convergence of the call price")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("convergence.png", dpi=150)


def plot_greeks(K, T, r, sigma, q=0.0):
    spots = np.linspace(0.6 * K, 1.4 * K, 80)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, name in zip(axes.flat, ["delta", "gamma", "vega", "theta"]):
        ax.plot(spots, [bs_greeks(s, K, T, r, sigma, "call", q)[name] for s in spots])
        ax.axvline(K, color="grey", linestyle=":")
        ax.set_title(name)
        ax.grid(alpha=0.3)
    fig.suptitle("Call greeks as a function of the spot")
    fig.tight_layout()
    fig.savefig("greeks.png", dpi=150)


if __name__ == "__main__":
    r, sigma, T, q = 0.03, 0.20, 1.0, 0.0

    for K in (90, 100, 110):          # in, at, out of the money (for the call)
        compare(100, K, T, r, sigma, q)

    compare_greeks(100, 100, T, r, sigma, q)

    # put-call parity as a sanity check: C - P = S0*exp(-qT) - K*exp(-rT)
    c = black_scholes(100, 100, T, r, sigma, "call", q)
    p = black_scholes(100, 100, T, r, sigma, "put", q)
    print("parity:", round(c - p, 6), "vs", round(100 * np.exp(-q * T) - 100 * np.exp(-r * T), 6))

    # recover sigma from a price: should give back 0.20
    print("implied vol of the BS call price:", round(implied_vol(c, 100, 100, T, r, "call", q), 6))

    plot_convergence(100, 100, T, r, sigma, q)
    plot_greeks(100, T, r, sigma, q)
    plt.show()
