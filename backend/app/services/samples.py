"""Small, realistic, generated datasets so a new user can try the whole workflow in one click. No downloads, no licences."""
import numpy as np
import pandas as pd

SAMPLES = {
    "churn": {"name": "Customer churn", "blurb": "Which customers are about to leave? Predict a category, find drivers, test differences between plans.", "rows": 1500, "tags": ["classification", "statistics"]},
    "housing": {"name": "House prices", "blurb": "Predict a price from size, age and location. Great for regression, feature selection and PCA.", "rows": 1200, "tags": ["regression", "PCA"]},
    "sales": {"name": "Monthly sales", "blurb": "Three years of sales by month: spot trend and seasonality, then forecast the next quarter.", "rows": 36, "tags": ["time series"]},
    "segments": {"name": "Shopper segments", "blurb": "Spending habits of shoppers. Explore with PCA, t-SNE or UMAP and discover natural groups.", "rows": 900, "tags": ["clustering", "dimensionality reduction"]},
}


def make(key: str) -> tuple[str, pd.DataFrame]:
    rng = np.random.default_rng(7)
    if key == "churn":
        n = 1500
        plan = rng.choice(["Basic", "Standard", "Premium"], n, p=[.5, .33, .17])
        tenure = rng.integers(1, 72, n)
        monthly = np.where(plan == "Basic", 29, np.where(plan == "Standard", 54, 89)) + rng.normal(0, 6, n)
        support = rng.poisson(np.where(plan == "Basic", 2.6, 1.4), n)
        age = rng.normal(42, 13, n).clip(18, 85).round()
        logit = -0.6 + 0.9 * (plan == "Basic") - 0.04 * tenure + 0.25 * support + 0.012 * (monthly - 50) - 0.01 * (age - 40)
        churn = rng.random(n) < 1 / (1 + np.exp(-logit))
        df = pd.DataFrame({"customer_id": np.arange(10001, 10001 + n), "age": age, "plan": plan, "tenure_months": tenure, "monthly_charge": monthly.round(2),
                           "support_calls": support, "contract": rng.choice(["Monthly", "Yearly"], n, p=[.7, .3]), "signup_date": (pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(0, 2000, n), unit="D")).strftime("%Y-%m-%d"),
                           "churned": np.where(churn, "Yes", "No")})
        df.loc[rng.choice(n, 60, replace=False), "age"] = np.nan
        df.loc[rng.choice(n, 40, replace=False), "monthly_charge"] = np.nan
        return "Customer churn", df
    if key == "housing":
        n = 1200
        sqft = rng.normal(1700, 520, n).clip(480, 4200).round()
        beds = np.clip((sqft / 600 + rng.normal(0, .7, n)).round(), 1, 7)
        age = rng.integers(0, 90, n)
        hood = rng.choice(["Riverside", "Old Town", "Hillcrest", "Docklands"], n, p=[.3, .3, .25, .15])
        base = {"Riverside": 1.15, "Old Town": 1.0, "Hillcrest": 1.35, "Docklands": 0.85}
        dist = rng.gamma(2.2, 2.6, n)
        price = (sqft * 165 * np.array([base[h] for h in hood]) - age * 900 - dist * 4200 + beds * 6000 + rng.normal(0, 22000, n)).clip(60000)
        df = pd.DataFrame({"sqft": sqft, "bedrooms": beds, "age_years": age, "neighbourhood": hood, "distance_to_center_km": dist.round(1), "has_garage": rng.choice(["Yes", "No"], n, p=[.6, .4]),
                           "price": price.round(-2)})
        df["sqft_copy"] = (df.sqft * 0.0929).round(1)  # square metres: a redundant column on purpose
        df.loc[rng.choice(n, 50, replace=False), "age_years"] = np.nan
        return "House prices", df
    if key == "sales":
        m = pd.date_range("2022-01-01", periods=36, freq="MS")
        t = np.arange(36)
        v = 1000 + 22 * t + 160 * np.sin(2 * np.pi * (t - 2) / 12) + rng.normal(0, 40, 36)
        return "Monthly sales", pd.DataFrame({"month": m.strftime("%Y-%m-%d"), "sales": v.round(0), "marketing_spend": (300 + 5 * t + rng.normal(0, 25, 36)).round(0)})
    if key == "segments":
        n = 900
        g = rng.choice(3, n, p=[.4, .35, .25])
        centers = np.array([[20, 4, 2, 60], [65, 14, 9, 25], [140, 3, 16, 40]])
        X = centers[g] + rng.normal(0, [8, 1.5, 1.8, 9], (n, 4))
        df = pd.DataFrame(X.clip(0).round(1), columns=["monthly_spend", "visits_per_month", "avg_basket_items", "avg_age"])
        df["loyalty_tier"] = np.where(g == 2, rng.choice(["Gold", "Silver"], n, p=[.7, .3]), rng.choice(["Silver", "Bronze"], n))
        df["online_share_pct"] = np.clip(40 + (g - 1) * 20 + rng.normal(0, 12, n), 0, 100).round(0)
        return "Shopper segments", df
    raise KeyError(key)
