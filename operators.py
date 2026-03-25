"""
WorldQuant 101 Formulaic Alphas — Operator Library
All operators work on DataFrames where rows=dates, cols=tickers.
"""

import numpy as np
import pandas as pd


# ── Cross-Sectional Operators ──────────────────────────────────────

def rank(df):
    """Cross-sectional percentile rank [0,1] across all stocks at each timestamp."""
    return df.rank(axis=1, pct=True)


def scale(df, a=1):
    """Rescale so sum(abs(x)) = a at each timestamp."""
    return df.mul(a).div(df.abs().sum(axis=1), axis=0)


# ── Time-Series Operators ──────────────────────────────────────────

def delta(df, d):
    """x(t) - x(t-d)."""
    d = int(d)
    return df - df.shift(d)


def delay(df, d):
    """Value of x from d days ago."""
    d = int(d)
    return df.shift(d)


def correlation(x, y, d):
    """Rolling Pearson correlation over d days."""
    d = int(d)
    return x.rolling(d, min_periods=max(d // 2, 2)).corr(y)


def covariance(x, y, d):
    """Rolling covariance over d days."""
    d = int(d)
    return x.rolling(d, min_periods=max(d // 2, 2)).cov(y)


def ts_min(df, d):
    """Rolling minimum over d days."""
    d = int(d)
    return df.rolling(d, min_periods=max(d // 2, 1)).min()


def ts_max(df, d):
    """Rolling maximum over d days."""
    d = int(d)
    return df.rolling(d, min_periods=max(d // 2, 1)).max()


def ts_argmax(df, d):
    """Index of max value in rolling d-day window (0 = today)."""
    d = int(d)
    return df.rolling(d, min_periods=max(d // 2, 1)).apply(
        lambda x: x.argmax(), raw=True
    )


def ts_argmin(df, d):
    """Index of min value in rolling d-day window (0 = today)."""
    d = int(d)
    return df.rolling(d, min_periods=max(d // 2, 1)).apply(
        lambda x: x.argmin(), raw=True
    )


def ts_rank(df, d):
    """Time-series rank of current value within past d days (percentile)."""
    d = int(d)
    return df.rolling(d, min_periods=max(d // 2, 1)).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )


def sum_ts(df, d):
    """Rolling sum over d days."""
    d = int(d)
    return df.rolling(d, min_periods=max(d // 2, 1)).sum()


def product(df, d):
    """Rolling product over d days."""
    d = int(d)
    return df.rolling(d, min_periods=max(d // 2, 1)).apply(
        lambda x: np.prod(x), raw=True
    )


def stddev(df, d):
    """Rolling standard deviation over d days."""
    d = int(d)
    return df.rolling(d, min_periods=max(d // 2, 2)).std()


def decay_linear(df, d):
    """Weighted moving average with linearly decaying weights [d, d-1, ..., 1]."""
    d = int(d)
    weights = np.arange(1, d + 1, dtype=float)
    weights = weights / weights.sum()

    def _wma(x):
        if len(x) < d:
            return np.nan
        return np.dot(x[-d:], weights)

    return df.rolling(d, min_periods=d).apply(_wma, raw=True)


# ── Math Operators ─────────────────────────────────────────────────

def signed_power(df, a):
    """sign(x) * |x|^a."""
    return np.sign(df) * np.abs(df) ** a


def log(df):
    """Natural logarithm."""
    return np.log(df.replace(0, np.nan))


def abs_val(df):
    """Absolute value."""
    return df.abs()


def sign(df):
    """Sign function: -1, 0, or 1."""
    return np.sign(df)


# ── Industry Neutralization ────────────────────────────────────────

# Sector mapping for S&P 100 (GICS sectors)
SECTOR_MAP = {
    "AAPL": "Tech", "ABBV": "Health", "ABT": "Health", "ACN": "Tech", "ADBE": "Tech",
    "AIG": "Finance", "AMD": "Tech", "AMGN": "Health", "AMT": "RealEstate", "AMZN": "ConsDisc",
    "AVGO": "Tech", "AXP": "Finance", "BA": "Industrial", "BAC": "Finance", "BK": "Finance",
    "BKNG": "ConsDisc", "BLK": "Finance", "BMY": "Health", "BRK-B": "Finance", "C": "Finance",
    "CAT": "Industrial", "CHTR": "CommServ", "CL": "ConsStap", "CMCSA": "CommServ", "COF": "Finance",
    "COP": "Energy", "COST": "ConsStap", "CRM": "Tech", "CSCO": "Tech", "CVS": "Health",
    "CVX": "Energy", "DE": "Industrial", "DHR": "Health", "DIS": "CommServ", "DOW": "Materials",
    "DUK": "Utilities", "EMR": "Industrial", "EXC": "Utilities", "F": "ConsDisc", "FDX": "Industrial",
    "GD": "Industrial", "GE": "Industrial", "GILD": "Health", "GM": "ConsDisc", "GOOG": "CommServ",
    "GS": "Finance", "HD": "ConsDisc", "HON": "Industrial", "IBM": "Tech", "INTC": "Tech",
    "INTU": "Tech", "JNJ": "Health", "JPM": "Finance", "KHC": "ConsStap", "KO": "ConsStap",
    "LIN": "Materials", "LLY": "Health", "LMT": "Industrial", "LOW": "ConsDisc", "MA": "Finance",
    "MCD": "ConsDisc", "MDLZ": "ConsStap", "MDT": "Health", "MET": "Finance", "META": "CommServ",
    "MMM": "Industrial", "MO": "ConsStap", "MRK": "Health", "MS": "Finance", "MSFT": "Tech",
    "NEE": "Utilities", "NFLX": "CommServ", "NKE": "ConsDisc", "NVDA": "Tech", "ORCL": "Tech",
    "PEP": "ConsStap", "PFE": "Health", "PG": "ConsStap", "PM": "ConsStap", "PYPL": "Finance",
    "QCOM": "Tech", "RTX": "Industrial", "SBUX": "ConsDisc", "SCHW": "Finance", "SO": "Utilities",
    "SPG": "RealEstate", "T": "CommServ", "TGT": "ConsDisc", "TMO": "Health", "TMUS": "CommServ",
    "TSLA": "ConsDisc", "TXN": "Tech", "UNH": "Health", "UNP": "Industrial", "UPS": "Industrial",
    "USB": "Finance", "V": "Finance", "VZ": "CommServ", "WFC": "Finance", "WMT": "ConsStap",
    "XOM": "Energy",
}

# Sub-industry (finer grouping) — simplified 2-level
SUBINDUSTRY_MAP = {
    "AAPL": "ConsElec", "ABBV": "Pharma", "ABT": "MedDev", "ACN": "ITServ", "ADBE": "Software",
    "AIG": "Insurance", "AMD": "Semicon", "AMGN": "Biotech", "AMT": "REIT", "AMZN": "Ecomm",
    "AVGO": "Semicon", "AXP": "ConsFin", "BA": "Aero", "BAC": "Bank", "BK": "Bank",
    "BKNG": "Travel", "BLK": "AssetMgmt", "BMY": "Pharma", "BRK-B": "Insurance", "C": "Bank",
    "CAT": "Machinery", "CHTR": "Cable", "CL": "HPC", "CMCSA": "Cable", "COF": "ConsFin",
    "COP": "OilGas", "COST": "Retail", "CRM": "Software", "CSCO": "Network", "CVS": "Pharmacy",
    "CVX": "OilGas", "DE": "Machinery", "DHR": "MedDev", "DIS": "Media", "DOW": "Chemical",
    "DUK": "ElecUtil", "EMR": "Machinery", "EXC": "ElecUtil", "F": "Auto", "FDX": "Logistics",
    "GD": "Aero", "GE": "Aero", "GILD": "Biotech", "GM": "Auto", "GOOG": "Internet",
    "GS": "InvBank", "HD": "Retail", "HON": "Conglom", "IBM": "ITServ", "INTC": "Semicon",
    "INTU": "Software", "JNJ": "Pharma", "JPM": "Bank", "KHC": "Food", "KO": "Beverage",
    "LIN": "Chemical", "LLY": "Pharma", "LMT": "Aero", "LOW": "Retail", "MA": "ConsFin",
    "MCD": "Restaurant", "MDLZ": "Food", "MDT": "MedDev", "MET": "Insurance", "META": "Internet",
    "MMM": "Conglom", "MO": "Tobacco", "MRK": "Pharma", "MS": "InvBank", "MSFT": "Software",
    "NEE": "ElecUtil", "NFLX": "Media", "NKE": "Apparel", "NVDA": "Semicon", "ORCL": "Software",
    "PEP": "Beverage", "PFE": "Pharma", "PG": "HPC", "PM": "Tobacco", "PYPL": "ConsFin",
    "QCOM": "Semicon", "RTX": "Aero", "SBUX": "Restaurant", "SCHW": "AssetMgmt", "SO": "ElecUtil",
    "SPG": "REIT", "T": "Telecom", "TGT": "Retail", "TMO": "MedDev", "TMUS": "Telecom",
    "TSLA": "Auto", "TXN": "Semicon", "UNH": "Insurance", "UNP": "Railroad", "UPS": "Logistics",
    "USB": "Bank", "V": "ConsFin", "VZ": "Telecom", "WFC": "Bank", "WMT": "Retail",
    "XOM": "OilGas",
}


def ind_neutralize(df, level="sector"):
    """
    Cross-sectionally demean within each industry group.
    Removes industry effects by subtracting group mean at each timestamp.
    level: 'sector', 'industry' (same as sector here), or 'subindustry'
    """
    mapping = SUBINDUSTRY_MAP if level == "subindustry" else SECTOR_MAP

    # Map columns to groups
    groups = {}
    for col in df.columns:
        g = mapping.get(col, "Other")
        if g not in groups:
            groups[g] = []
        groups[g].append(col)

    result = df.copy()
    for group_cols in groups.values():
        present = [c for c in group_cols if c in df.columns]
        if len(present) > 1:
            group_mean = df[present].mean(axis=1)
            for c in present:
                result[c] = df[c] - group_mean
        # If only 1 stock in group, neutralized value is 0
        elif len(present) == 1:
            result[present[0]] = 0

    return result


# ── Helpers ────────────────────────────────────────────────────────

def adv(volume, d):
    """Average daily volume over d days."""
    d = int(d)
    return volume.rolling(d, min_periods=max(d // 2, 1)).mean()


def returns(close):
    """Daily close-to-close returns."""
    return close.pct_change()


def vwap_approx(high, low, close):
    """Approximate VWAP as typical price (H+L+C)/3 when true VWAP unavailable."""
    return (high + low + close) / 3
