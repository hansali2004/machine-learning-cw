import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
data=pd.read_csv(r"C:\\Users\\Hansali\\Downloads\\world_bank_data_dev80-23++.csv")
INDICATOR_COLUMNS = [
    "GDPpc_2017$", "Population_total", "Life_exectancy", "Literacy_rate",
"Unemploymlent_rate", "Energy_use", "Fertility_rate", "Poverty_ratio",
"Primary_school_enrolmet_rate", "Exports_2017$"
]

def impute(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.sort_values(["country", "date"])
    data[INDICATOR_COLUMNS] = data.groupby("country")[INDICATOR_COLUMNS].ffill().bfill()
    return data

def normalize_country_zscore(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    # country-wise mean/std
    means = data.groupby("country")[INDICATOR_COLUMNS].transform("mean")
    stds  = data.groupby("country")[INDICATOR_COLUMNS].transform("std").replace(0, 1)
    data[INDICATOR_COLUMNS] = (data[INDICATOR_COLUMNS] - means) / stds
    return data
            
def make_sequences(df, indicators, window=5):
    X_list = []
    country_list = []
    start_year_list = []

    for country, g in df.groupby("country"):
        g = g.sort_values("date")
        years = g["date"].dt.year.to_numpy()
        values = g[indicators].to_numpy()

        # Safety: ensure we truly have 1980..2023 consecutively
        expected_years = np.arange(1980, 2024)
        if len(years) != 44 or not np.array_equal(years, expected_years):
            # Skip or handle (depends on your coursework rules)
            continue

        # Sliding windows: 44 - 5 + 1 = 40 windows
        for i in range(len(values) - window + 1):
            X_list.append(values[i:i+window])          # shape (5,10)
            country_list.append(country)
            start_year_list.append(int(years[i]))      # e.g., 1980..2019

    X = np.stack(X_list)  # (N, 5, 10)
    return X, np.array(country_list), np.array(start_year_list)

#Plotting - Only call this when this file runs
if __name__ == "__main__":
    data = impute(data)
    data = normalize_country_zscore(data)
    Countries = ["United States", "China", "Russian Federation", "Brazil"]
    for Indicator in INDICATOR_COLUMNS:
        plt.figure(figsize=(8, 4))
        for country in Countries:
            subset = data[data["country"] == country]
            plt.plot(subset["date"], subset[Indicator], label=country)
        plt.xlabel("Year")
        plt.ylabel(Indicator)
        plt.title(f"{Indicator} (1980–2023)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
