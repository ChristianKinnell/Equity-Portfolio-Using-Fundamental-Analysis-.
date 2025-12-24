import pandas as pd
import numpy as np
import yfinance as yf
import cvxpy as cp
import datetime as dt
import matplotlib.pyplot as plt

universe = {
    "BABA":  ("China", "Consumer"),
    "PDD":   ("China", "Consumer"),
    "JD":    ("China", "Consumer"),
    "TCEHY": ("China", "Tech"),
    "TSM":   ("Taiwan", "Tech"),
    "INFY":  ("India", "Tech"),
    "HDB":   ("India", "Financials"),
    "VALE":  ("Brazil", "Materials"),
    "PBR":   ("Brazil", "Energy"),
    "ITUB":  ("Brazil", "Financials"),
    "MELI":  ("LatAm", "Consumer"),
    "YPF":   ("Argentina", "Energy"),
}

tickers = list(universe.keys())
def get_fundamentals(tickers):
    """Fetch a set of fundamentals via yfinance.info; returns DataFrame indexed by ticker."""
    records = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).info or {}
        except Exception:
            info = {}
        records[t] = {
            "pe": info.get("trailingPE"),
            "pb": info.get("priceToBook"),
            "roe": info.get("returnOnEquity"),
            "margin": info.get("operatingMargins"),
            "de": info.get("debtToEquity"),
            "beta": info.get("beta"),
        }
    return pd.DataFrame.from_dict(records, orient="index")


# ----- fundamentals and preprocessing -----
df = get_fundamentals(tickers)
df = df.apply(pd.to_numeric, errors="coerce")

# fill numeric columns with medians
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if num_cols:
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# winsorize numeric columns to 2-98 percentiles (column-wise)
if num_cols:
    lower = df[num_cols].quantile(0.02)
    upper = df[num_cols].quantile(0.98)
    df[num_cols] = df[num_cols].clip(lower=lower, upper=upper, axis=1)

# add categorical meta
cats = pd.DataFrame.from_dict(universe, orient="index", columns=["country", "sector"])
df = df.join(cats)

def z(series):
    s = series.dropna()
    if s.std(ddof=0) == 0 or s.empty:
        return (series - series.mean())  # fallback
    return (series - series.mean()) / series.std(ddof=0)


# make transformations robust to zeros/nans
# invert where appropriate; guard divide-by-zero and invalid values
with np.errstate(divide="ignore", invalid="ignore"):
    inv_pe = (1.0 / df["pe"]).replace([np.inf, -np.inf], np.nan)
    inv_pb = (1.0 / df["pb"]).replace([np.inf, -np.inf], np.nan)
    inv_de = (1.0 / df["de"]).replace([np.inf, -np.inf], np.nan)

df["value"] = 0.5 * z(inv_pe) + 0.5 * z(inv_pb)
df["quality"] = 0.5 * z(df["roe"]) + 0.5 * z(df["margin"])
df["risk"] = z(inv_de)
df["stability"] = -z(df["beta"])

df["score_raw"] = (
    0.35 * df["value"]
    + 0.35 * df["quality"]
    + 0.20 * df["risk"]
    + 0.10 * df["stability"]
)

# relative scores by country/sector and combined score
df["score_country"] = df.groupby("country")["score_raw"].transform(lambda g: g - g.mean())
df["score_sector"] = df.groupby("sector")["score_raw"].transform(lambda g: g - g.mean())
df["score"] = df[["score_country", "score_sector"]].mean(axis=1)

# market data
end = dt.date.today()
start = end - dt.timedelta(days=365)

raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
# Extract Adj Close robustly
if isinstance(raw.columns, pd.MultiIndex):
    if "Adj Close" in raw.columns.get_level_values(0):
        prices = raw.xs("Adj Close", axis=1, level=0).copy()
    elif "Close" in raw.columns.get_level_values(0):
        prices = raw.xs("Close", axis=1, level=0).copy()
    else:
        # fallback to numeric columns
        prices = raw.select_dtypes(include=[np.number]).copy()
else:
    if "Adj Close" in raw.columns:
        prices = raw["Adj Close"].to_frame() if raw["Adj Close"].ndim == 1 else raw["Adj Close"].copy()
    elif "Close" in raw.columns:
        prices = raw["Close"].to_frame() if raw["Close"].ndim == 1 else raw["Close"].copy()
    else:
        prices = raw.select_dtypes(include=[np.number]).copy()

# tickers with no data
prices = prices.dropna(axis=1, how="all")
assets = list(prices.columns)

if len(assets) < 2:
    raise RuntimeError("Insufficient market data retrieved for the given tickers.")

# align fundamentals to available assets
df = df.reindex(assets)
# refill any remaining numeric NaNs in df with column medians
num_cols = df.select_dtypes(include=[np.number]).columns
if not df[num_cols].notna().all(axis=None):
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# returns & covariance
rets = prices.pct_change(fill_method=None).dropna(how="all")
rets = rets.dropna(axis=1, how="all")
if rets.shape[0] < 10:
    raise RuntimeError("Insufficient return history to estimate covariance reliably.")

cov = rets.cov()

# liquidity proxy: average dollar vol (price * 1e6) pct change mean as a rough proxy
avg_dollar_vol = (prices * 1e6).pct_change(fill_method=None).abs().mean()
liquid = avg_dollar_vol > avg_dollar_vol.quantile(0.2)

max_weight = 0.12
liquidity_cap = pd.Series(np.where(liquid.reindex(assets, fill_value=False), max_weight, 0.05), index=assets)

# optimization inputs
mu = df["score"].reindex(assets).fillna(0.0).values 
Sigma = cov.reindex(index=assets, columns=assets).fillna(0.0).values
n = len(assets)

# previous weights: uniform on available assets
prev_w = pd.Series(1.0 / n, index=assets)

# cvxpy variables
w = cp.Variable(n)
risk_aversion = 10.0
turnover = cp.norm1(w - prev_w.values)
tc = 0.003 * turnover

# objective: maximize expected score minus risk penalty and transaction cost
objective = cp.Maximize(mu @ w - risk_aversion * cp.quad_form(w, Sigma) - tc)

constraints = [
    cp.sum(w) == 1,
    w >= 0,
    w <= np.array(liquidity_cap.values, dtype=float),
    cp.norm1(w - prev_w.values) <= 0.25,
]

prob = cp.Problem(objective, constraints)
try:
    prob.solve(solver=cp.OSQP, warm_start=True)
except Exception:
    prob.solve(solver=cp.SCS)

if w.value is None:
    # fallback to equal weights if solver failed
    opt_w = pd.Series(1.0 / n, index=assets)
else:
    opt_w = pd.Series(np.maximum(w.value, 0.0), index=assets)
    if opt_w.sum() <= 0:
        opt_w = pd.Series(1.0 / n, index=assets)
    else:
        opt_w = opt_w / opt_w.sum()

# attach weights back to df (for available assets only)
df["opt_weight"] = 0.0
df.loc[assets, "opt_weight"] = opt_w.reindex(df.index).fillna(0.0)

# Output
print("\n=Optimized EM Portfolio=\n")
print(df[["country", "sector", "score", "opt_weight"]].sort_values("opt_weight", ascending=False))

# Plot scores and weights
plt.figure(figsize=(10, 5))
df_sorted = df.sort_values("score", ascending=False)
ax = df_sorted["score"].plot(kind="bar", color="#1b8a5a", width=0.7)
ax.set_title("Equity Portfolio (Fundamental) - Stock Scores", fontsize=14)
ax.set_xlabel("Ticker")
ax.set_ylabel("Score")
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()

plt.figure(figsize=(10, 4))
opt_w.sort_values(ascending=False).plot(kind="bar", color="#2b7f5b", width=0.6)
plt.title("Optimized Weights")
plt.xlabel("Ticker")
plt.ylabel("Weight")
plt.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.show()

