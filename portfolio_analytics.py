import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize

# --- settings: edit these ---
tickers = ["AAPL", "MSFT", "NVDA", "MC.PA", "AIR.PA", "TTE.PA"]
benchmark = "^FCHI"          # CAC 40, use "^GSPC" for the S&P 500
start = "2020-01-01"
risk_free = 0.02             # annual, rough assumption
trading_days = 252


def get_prices():
    data = yf.download(tickers + [benchmark], start=start, auto_adjust=True, progress=False)
    prices = data["Close"]
    # US and French markets don't close on the same days: fill the holes,
    # then drop what's still empty at the start of the sample
    return prices.ffill().dropna()


def ann_return(r):
    years = len(r) / trading_days
    return (1 + r).prod() ** (1 / years) - 1


def ann_vol(r):
    return r.std() * np.sqrt(trading_days)


def drawdown(r):
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def var_cvar(r, level=0.95):
    # historical VaR: the daily loss exceeded only (1 - level) of the time
    var = -np.percentile(r, 100 * (1 - level))
    cvar = -r[r <= -var].mean()      # average loss on the days beyond VaR
    return var, cvar


def metrics_for(r, bench):
    ret, vol = ann_return(r), ann_vol(r)
    downside = r[r < 0].std() * np.sqrt(trading_days)
    max_dd = drawdown(r).min()
    var, cvar = var_cvar(r)

    beta = r.cov(bench) / bench.var()
    alpha = ret - (risk_free + beta * (ann_return(bench) - risk_free))   # Jensen's alpha
    active = r - bench
    te = ann_vol(active)

    return pd.Series({
        "Return": ret,
        "Volatility": vol,
        "Sharpe": (ret - risk_free) / vol,
        "Sortino": (ret - risk_free) / downside,
        "Max drawdown": max_dd,
        "Calmar": ret / abs(max_dd),
        "VaR 95% (1d)": var,
        "CVaR 95% (1d)": cvar,
        "Beta": beta,
        "Alpha": alpha,
        "Tracking error": te,
        "Info ratio": (ann_return(r) - ann_return(bench)) / te if te > 0 else np.nan,
    })


def compute_metrics(returns):
    bench = returns[benchmark]
    return returns.apply(lambda col: metrics_for(col, bench)).T


def port_stats(w, mu, cov):
    ret = w @ mu
    vol = np.sqrt(w @ cov @ w)
    return ret, vol


def optimise(mu, cov, objective):
    n = len(mu)
    if objective == "sharpe":
        fun = lambda w: -(port_stats(w, mu, cov)[0] - risk_free) / port_stats(w, mu, cov)[1]
    else:
        fun = lambda w: port_stats(w, mu, cov)[1]
    res = minimize(fun, np.ones(n) / n, method="SLSQP",
                   bounds=[(0, 1)] * n,                                   # long only
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    return res.x


def random_portfolios(mu, cov, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for w in rng.dirichlet(np.ones(len(mu)), n):
        ret, vol = port_stats(w, mu, cov)
        out.append((vol, ret, (ret - risk_free) / vol))
    return np.array(out)


def plot_performance(returns, cols):
    cum = 100 * (1 + returns[cols]).cumprod()
    plt.figure(figsize=(11, 6))
    for c in cols:
        if c == benchmark:
            plt.plot(cum[c], color="black", linestyle="--", linewidth=2.5, label=c)
        else:
            plt.plot(cum[c], linewidth=1.3, label=c)
    plt.title("Cumulative performance (base 100)")
    plt.legend(ncol=2)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("performance.png", dpi=150)


def plot_drawdowns(returns, cols):
    plt.figure(figsize=(11, 5))
    for c in cols:
        plt.plot(drawdown(returns[c]), label=c, linewidth=1.3)
    plt.title("Drawdowns")
    plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("drawdowns.png", dpi=150)


def plot_correlation(returns):
    corr = returns.corr()
    plt.figure(figsize=(7, 6))
    plt.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
    plt.xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar()
    plt.title("Correlation of daily returns")
    plt.tight_layout()
    plt.savefig("correlation.png", dpi=150)


def plot_rolling_vol(returns, window=60):
    rolling = returns.rolling(window).std() * np.sqrt(trading_days)
    plt.figure(figsize=(11, 5))
    plt.plot(rolling[benchmark], color="black", linewidth=2, label=benchmark)
    plt.plot(rolling[tickers].mean(axis=1), label="average of the stocks")
    plt.title(f"Rolling {window}-day volatility")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("rolling_vol.png", dpi=150)


def plot_frontier(cloud, special):
    plt.figure(figsize=(9, 6))
    sc = plt.scatter(cloud[:, 0], cloud[:, 1], c=cloud[:, 2], s=6, cmap="viridis")
    plt.colorbar(sc, label="Sharpe")
    for name, (vol, ret) in special.items():
        plt.scatter(vol, ret, s=120, marker="*", edgecolor="black", label=name, zorder=3)
    plt.xlabel("Volatility")
    plt.ylabel("Return")
    plt.title("Random long-only portfolios and the optimised ones")
    plt.legend()
    plt.tight_layout()
    plt.savefig("frontier.png", dpi=150)


if __name__ == "__main__":
    prices = get_prices()
    returns = prices.pct_change().dropna()

    # returns are in each stock's own currency (USD for the US names, EUR for
    # the French ones), no FX adjustment
    stocks = returns[tickers]
    mu = stocks.mean().values * trading_days
    cov = stocks.cov().values * trading_days

    w_eq = np.ones(len(tickers)) / len(tickers)
    w_sharpe = optimise(mu, cov, "sharpe")
    w_minvol = optimise(mu, cov, "minvol")

    # daily-rebalanced portfolios (weights held constant, simple approximation)
    returns["Equal weight"] = stocks @ w_eq
    returns["Max Sharpe"] = stocks @ w_sharpe
    returns["Min vol"] = stocks @ w_minvol

    table = compute_metrics(returns)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(table.round(3).sort_values("Sharpe", ascending=False))

    print("\nOptimised weights")
    print(pd.DataFrame({"Max Sharpe": w_sharpe, "Min vol": w_minvol}, index=tickers).round(3))
    # careful: the weights are fitted on the same period they are evaluated on,
    # so the optimised portfolios look better than they would out of sample

    table.to_csv("metrics.csv")
    book = [benchmark, "Equal weight", "Max Sharpe", "Min vol"]
    plot_performance(returns, book)
    plot_drawdowns(returns, book)
    plot_correlation(returns[tickers + [benchmark]])
    plot_rolling_vol(returns[tickers + [benchmark]])
    special = {}
    for name, w in [("Equal weight", w_eq), ("Max Sharpe", w_sharpe), ("Min vol", w_minvol)]:
        ret, vol = port_stats(w, mu, cov)
        special[name] = (vol, ret)
    plot_frontier(random_portfolios(mu, cov), special)
    plt.show()
