# Equity Portfolio Analytics Tool

Python tool that takes a watchlist of stocks and a benchmark (CAC 40 or S&P 500)
and computes, for each stock and for three portfolios (equal weight, max Sharpe,
min volatility):

- annualised return and volatility, Sharpe, Sortino, Calmar
- maximum drawdown, historical VaR and CVaR at 95%
- beta, Jensen's alpha, tracking error, information ratio

Plots: cumulative performance vs benchmark, drawdowns, correlation matrix,
rolling volatility, random portfolios with the optimised ones (efficient frontier).

Stack: Python, pandas, NumPy, SciPy, yfinance, Matplotlib.

    pip install -r requirements.txt
    python portfolio_analytics.py

Settings (tickers, benchmark, start date, risk-free rate) are at the top of the script.

Limits: returns are in local currency (no FX adjustment); optimised weights are
fitted in-sample, so they flatter the result; portfolios are rebalanced daily
to constant weights, which ignores transaction costs.
