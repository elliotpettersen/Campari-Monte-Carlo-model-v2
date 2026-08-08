"""
Monte Carlo stock simulator (standalone script version)
Adapted from: https://github.com/chrispathway/monte-carlo-stock-sim

WHAT THIS DOES
Pulls a stock's real price history, measures how fast it has tended to
drift upward and how much it bounces around while doing it, then uses
those two numbers to simulate thousands of possible "next year" price
paths. One simulated year means nothing on its own -- ten thousand of
them show you the shape of the risk.

HOW TO RUN IT
1) Make sure Python 3 is installed (python3 --version in a terminal).
2) Install the three packages this needs (one-time):
       pip install yfinance numpy pandas matplotlib
   (If "pip" doesn't work, try "pip3" instead.)
3) Run the script:
       python3 monte_carlo.py
4) It prints a summary to the terminal and saves a chart image
   (monte_carlo_result.png) in the same folder -- open that file to see
   the picture.

TO CHANGE THE STOCK
Edit the TICKER line just below (under "SETTINGS"). Use whatever symbol
Yahoo Finance recognises, e.g. "AAPL", "MSFT", "^GSPC" (S&P 500),
"BTC-USD". Campari's real listing is "CPR.MI" (Milan) -- the Gettex
ticker DVC3 is just a secondary trading line for the same shares, so
CPR.MI is what to simulate.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import yfinance as yf

# ----------------------------- SETTINGS -----------------------------
TICKER        = "CPR.MI"  # <-- change this to simulate a different stock
YEARS_HISTORY = 3         # how much past data to measure drift/volatility from
HORIZON_DAYS  = 252       # how far ahead to simulate (252 = one trading year)
N_SIMULATIONS = 10_000    # how many random futures to roll -- every one is drawn on the chart
SEED          = 42        # fixed so results are reproducible; set to None for fresh dice each run
OUTPUT_IMAGE  = "monte_carlo_result.png"
# ----------------------------------------------------------------------

TRADING_DAYS = 252

plt.rcParams.update({
    "figure.figsize":   (11, 6),
    "figure.dpi":        120,
    "figure.facecolor": "#0B0B0F",
    "axes.facecolor":   "#0B0B0F",
    "savefig.facecolor": "#0B0B0F",
    "text.color":        "#E8E8EA",
    "axes.labelcolor":   "#E8E8EA",
    "axes.edgecolor":    "#2A2A33",
    "xtick.color":       "#9A9AA6",
    "ytick.color":       "#9A9AA6",
    "axes.titlecolor":   "#FFFFFF",
    "axes.grid":         True,
    "grid.color":        "#1C1C24",
    "grid.linewidth":    0.8,
    "legend.facecolor":  "#14141B",
    "legend.edgecolor":  "#2A2A33",
    "font.size":         11,
})


def fetch_history(ticker, years):
    data = yf.Ticker(ticker).history(period=f"{years}y", auto_adjust=True)
    if data.empty:
        raise ValueError(
            f"No price data for {ticker!r}. Check the symbol on finance.yahoo.com "
            "-- non-US listings usually need a suffix, e.g. CPR.MI, SAP.DE, 7203.T"
        )
    return data


def run_simulation():
    print(f"Fetching {YEARS_HISTORY} years of price history for {TICKER} ...")
    history = fetch_history(TICKER, YEARS_HISTORY)
    closes = history["Close"].dropna()
    spot = float(closes.iloc[-1])

    try:
        name = yf.Ticker(TICKER).info.get("shortName") or TICKER
    except Exception:
        name = TICKER
    name = " ".join(name.split())

    print(f"{name} ({TICKER})")
    print(f"{len(closes):,} trading days   {closes.index[0]:%d %b %Y} -> {closes.index[-1]:%d %b %Y}")
    print(f"Last close: {spot:,.2f}")

    # Daily log returns -> drift (mu) and volatility (sigma)
    log_returns = np.log(closes / closes.shift(1)).dropna()
    mu = log_returns.mean()
    sigma = log_returns.std()

    print(f"\nDaily drift (mu):      {mu:.6f}")
    print(f"Daily volatility (sd):  {sigma:.6f}")
    print(f"Annualised volatility:  {sigma * np.sqrt(TRADING_DAYS):.2%}")

    rng = np.random.default_rng(SEED)

    # Simulate N_SIMULATIONS random price paths using geometric Brownian motion
    daily_shocks = rng.normal(
        loc=(mu - 0.5 * sigma ** 2),
        scale=sigma,
        size=(N_SIMULATIONS, HORIZON_DAYS),
    )
    log_paths = np.cumsum(daily_shocks, axis=1)
    price_paths = spot * np.exp(log_paths)
    price_paths = np.hstack([np.full((N_SIMULATIONS, 1), spot), price_paths])

    ending_prices = price_paths[:, -1]

    p05, p25, p50, p75, p95 = np.percentile(ending_prices, [5, 25, 50, 75, 95])
    prob_up = (ending_prices > spot).mean()

    print(f"\n--- {HORIZON_DAYS}-trading-day outlook ({N_SIMULATIONS:,} simulations) ---")
    print(f"Current price:        {spot:,.2f}")
    print(f"Median simulated:     {p50:,.2f}  ({(p50/spot - 1):+.1%})")
    print(f"5th percentile:       {p05:,.2f}  ({(p05/spot - 1):+.1%})")
    print(f"25th percentile:      {p25:,.2f}  ({(p25/spot - 1):+.1%})")
    print(f"75th percentile:      {p75:,.2f}  ({(p75/spot - 1):+.1%})")
    print(f"95th percentile:      {p95:,.2f}  ({(p95/spot - 1):+.1%})")
    print(f"Probability price is higher than today: {prob_up:.1%}")

    # ---- Chart: every simulated path drawn as a faint, colour-ranked strand ----
    # Colour each of the N_SIMULATIONS lines by where its ending price ranks
    # against all the others (worst -> best). Low alpha means where many
    # strands overlap, it naturally builds up into a dense "heatmap" glow;
    # where few overlap (the tails), individual strands stay visible.
    days = np.arange(price_paths.shape[1])

    rank = np.empty(N_SIMULATIONS)
    rank[np.argsort(ending_prices)] = np.linspace(0.0, 1.0, N_SIMULATIONS)

    cmap = plt.get_cmap("turbo")
    strand_colors = cmap(rank)
    strand_colors[:, 3] = 0.035  # alpha -- low so it blends into a density cloud

    segments = np.stack([np.broadcast_to(days, price_paths.shape), price_paths], axis=2)

    fig, ax = plt.subplots()
    ax.add_collection(LineCollection(segments, colors=strand_colors, linewidths=0.6))

    best_idx = int(np.argmax(ending_prices))
    worst_idx = int(np.argmin(ending_prices))
    median_line = np.percentile(price_paths, 50, axis=0)

    best_color, median_color, worst_color, today_color = "#22C55E", "#FFFFFF", "#EF4444", "#9A9AA6"

    ax.plot(days, price_paths[best_idx], color=best_color, linewidth=1.8, zorder=5)
    ax.plot(days, median_line, color=median_color, linewidth=1.8, zorder=5)
    ax.plot(days, price_paths[worst_idx], color=worst_color, linewidth=1.8, zorder=5)
    ax.axhline(spot, color=today_color, linewidth=1.2, linestyle="--", zorder=5)

    legend_handles = [
        Line2D([0], [0], color=best_color, linewidth=2, label=f"best      {ending_prices[best_idx]:>8,.0f}"),
        Line2D([0], [0], color=median_color, linewidth=2, label=f"median    {p50:>8,.0f}"),
        Line2D([0], [0], color=worst_color, linewidth=2, label=f"worst     {ending_prices[worst_idx]:>8,.0f}"),
        Line2D([0], [0], color=today_color, linewidth=1.2, linestyle="--", label=f"today     {spot:>8,.0f}"),
    ]

    ax.set_xlim(days.min(), days.max())
    pad = (price_paths.max() - price_paths.min()) * 0.03
    ax.set_ylim(price_paths.min() - pad, price_paths.max() + pad)

    ax.set_title(f"{name} -- {N_SIMULATIONS:,} simulated years", loc="left")
    ax.set_xlabel("Trading days from today")
    ax.set_ylabel("Price")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, prop={"family": "monospace"})

    fig.tight_layout()
    fig.savefig(OUTPUT_IMAGE)
    print(f"\nChart saved to: {OUTPUT_IMAGE}")

    with open("monte_carlo_summary.txt", "w") as f:
        f.write(f"{name} ({TICKER}) -- Monte Carlo {HORIZON_DAYS}-trading-day outlook\n")
        f.write(f"Simulations: {N_SIMULATIONS:,}\n")
        f.write(f"History used: {len(closes):,} trading days ({closes.index[0]:%d %b %Y} -> {closes.index[-1]:%d %b %Y})\n\n")
        f.write(f"Current price:   {spot:,.2f}\n")
        f.write(f"Median simulated:{p50:,.2f}  ({(p50/spot - 1):+.1%})\n")
        f.write(f"5th percentile:  {p05:,.2f}  ({(p05/spot - 1):+.1%})\n")
        f.write(f"25th percentile: {p25:,.2f}  ({(p25/spot - 1):+.1%})\n")
        f.write(f"75th percentile: {p75:,.2f}  ({(p75/spot - 1):+.1%})\n")
        f.write(f"95th percentile: {p95:,.2f}  ({(p95/spot - 1):+.1%})\n")
        f.write(f"Probability price is higher than today: {prob_up:.1%}\n")
        f.write(f"\nAnnualised volatility: {sigma * np.sqrt(TRADING_DAYS):.2%}\n")
    print("Summary saved to: monte_carlo_summary.txt")


if __name__ == "__main__":
    run_simulation()
