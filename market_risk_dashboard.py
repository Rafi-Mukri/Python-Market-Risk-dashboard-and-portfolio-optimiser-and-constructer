import base64
import datetime as dt
import io
import os
import webbrowser

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


def fetch_price_data(tickers, start_date, end_date):
    prices = yf.download(tickers, start=start_date, end=end_date, progress=False)['Close']
    prices = prices.dropna(how='all')
    prices = prices.fillna(method='ffill').fillna(method='bfill')
    return prices


def compute_returns(prices):
    returns = np.log(prices / prices.shift(1)).dropna()
    return returns


def annualized_metrics(returns):
    trading_days = 252
    mean_daily = returns.mean()
    cov = returns.cov()
    mean_annual = mean_daily * trading_days
    vol_annual = np.sqrt(np.diag(cov) * trading_days)
    return mean_annual, vol_annual, cov


def portfolio_metrics(weights, mean_annual, cov, risk_free_rate=0.0):
    weights = np.array(weights)
    portfolio_return = weights @ mean_annual
    portfolio_vol = np.sqrt(weights @ cov @ weights)
    sharpe = (portfolio_return - risk_free_rate) / portfolio_vol if portfolio_vol != 0 else np.nan
    return portfolio_return, portfolio_vol, sharpe


def historical_var(returns, confidence_level=0.95):
    port_returns = returns.mean(axis=1)
    var = -np.percentile(port_returns, 100 - confidence_level * 100)
    cvar = -port_returns[port_returns <= np.percentile(port_returns, 100 - confidence_level * 100)].mean()
    return var, cvar


def monte_carlo_var(mean_daily, cov, weights, days=10, simulations=10000, confidence_level=0.95):
    mean_port = weights @ mean_daily
    std_port = np.sqrt(weights @ cov @ weights)
    simulated = np.random.normal(mean_port * days, std_port * np.sqrt(days), size=simulations)
    var = -np.percentile(simulated, 100 - confidence_level * 100)
    cvar = -simulated[simulated <= np.percentile(simulated, 100 - confidence_level * 100)].mean()
    return var, cvar, simulated


def risk_contribution(weights, cov):
    port_variance = weights @ cov @ weights
    marginal = cov @ weights
    contribution = weights * marginal / port_variance
    return contribution


def figure_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return encoded


def build_dashboard_html(summary_table, images, output_path):
    html = f"""
<html>
<head>
    <meta charset='utf-8'>
    <title>Market Risk Dashboard</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 24px; background: #f7f7f7; }}
        h1, h2 {{ color: #223a5e; }}
        table {{ border-collapse: collapse; width: 100%; max-width: 1100px; margin-bottom: 24px; }}
        th, td {{ border: 1px solid #ddd; padding: 10px; text-align: left; }}
        th {{ background: #335b8d; color: white; }}
        .card {{ background: white; border-radius: 12px; padding: 20px; margin-bottom: 24px; box-shadow: 0 2px 14px rgba(0,0,0,0.08); }}
        .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }}
        .metric {{ background: #edf4ff; border-radius: 8px; padding: 16px; }}
        img {{ max-width: 100%; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.07); }}
    </style>
</head>
<body>
    <h1>Market Risk Dashboard</h1>
    <div class='card'>
        <h2>Portfolio Risk Summary</h2>
        {summary_table}
    </div>
    <div class='card'>
        <h2>Charts</h2>
        {''.join(f"<div><img src='data:image/png;base64,{encoded}' alt='chart'></div><br>" for encoded in images)}
    </div>
</body>
</html>
"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)


def plot_cumulative_returns(prices):
    fig, ax = plt.subplots(figsize=(10, 5))
    normalized = prices / prices.iloc[0]
    normalized.plot(ax=ax, linewidth=1.4)
    ax.set_title('Normalized Cumulative Price Performance')
    ax.set_ylabel('Normalized Price')
    ax.grid(alpha=0.3)
    return fig


def plot_return_distribution(simulated, historical_var_value, historical_cvar_value):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(simulated, bins=50, color='#2b6cb0', alpha=0.75)
    ax.axvline(-historical_var_value, color='red', linestyle='--', linewidth=2, label=f'Historical VaR 95%: {-historical_var_value:.4f}')
    ax.axvline(-historical_cvar_value, color='darkred', linestyle=':', linewidth=2, label=f'Historical CVaR 95%: {-historical_cvar_value:.4f}')
    ax.set_title('Simulated Portfolio Return Distribution')
    ax.set_xlabel('Simulated Return')
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_risk_contribution(weights, tickers, contributions):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(tickers, contributions * 100, color='#1f77b4')
    ax.set_title('Portfolio Risk Contribution (%)')
    ax.set_ylabel('Percentage Contribution')
    ax.set_xticklabels(tickers, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    return fig


def plot_correlation_heatmap(cov):
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = cov.corr()
    im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=45, ha='right')
    ax.set_yticklabels(corr.index)
    ax.set_title('Asset Correlation Matrix')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Correlation')
    return fig


def format_summary(metrics):
    rows = ''.join(
        f"<tr><th>{label}</th><td>{value}</td></tr>" for label, value in metrics
    )
    return f"<table>{rows}</table>"


def main():
    tickers = ['SMGB.L', 'SGRO.L', 'EQIX', 'EXR', 'PLD', 'JMRE.L', 'PRAM.L', 'XSOP.L', 'JEMI.L', 'VAPU.L', 'VDPG.L', 'XFVT.L', 'IDAP.L', 'HSXD.L']
    end_date = dt.datetime.now()
    start_date = end_date - dt.timedelta(days=5 * 365)

    prices = fetch_price_data(tickers, start_date, end_date)
    returns = compute_returns(prices)
    mean_annual, vol_annual, cov = annualized_metrics(returns)

    weights = np.array([1.0 / len(tickers)] * len(tickers))
    port_return, port_vol, sharpe = portfolio_metrics(weights, mean_annual, cov)

    hist_var, hist_cvar = historical_var(returns, confidence_level=0.95)
    mc_var, mc_cvar, simulated_returns = monte_carlo_var(returns.mean(), returns.cov(), weights, days=10)
    contributions = risk_contribution(weights, cov)

    summary = [
        ('Portfolio Annual Return', f'{port_return:.2%}'),
        ('Portfolio Annual Volatility', f'{port_vol:.2%}'),
        ('Portfolio Sharpe Ratio', f'{sharpe:.2f}'),
        ('Historical VaR 95%', f'{hist_var:.4f}'),
        ('Historical CVaR 95%', f'{hist_cvar:.4f}'),
        ('Monte Carlo VaR 95% (10d)', f'{mc_var:.4f}'),
        ('Monte Carlo CVaR 95% (10d)', f'{mc_cvar:.4f}'),
        ('Number of Assets', len(tickers)),
        ('Data Range', f"{prices.index.min().date()} to {prices.index.max().date()}"),
    ]

    summary_html = format_summary(summary)
    images = [
        figure_to_base64(plot_cumulative_returns(prices)),
        figure_to_base64(plot_return_distribution(simulated_returns, hist_var, hist_cvar)),
        figure_to_base64(plot_risk_contribution(weights, tickers, contributions)),
        figure_to_base64(plot_correlation_heatmap(cov)),
    ]

    output_path = os.path.join(os.path.dirname(__file__), 'market_risk_dashboard.html')
    build_dashboard_html(summary_html, images, output_path)
    print(f'Dashboard saved to: {output_path}')
    webbrowser.open(f'file://{output_path}')


if __name__ == '__main__':
    main()    http://localhost:8501
