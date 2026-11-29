import pandas as pd 
import numpy as np

df = pd.read_csv("data/raw/energy_steel/Steel_industry_data.csv")

print(df.shape)
print(df.head())
print(df.info())
print(df.isna().sum())


print("*" * 50 )

kwh = df["Usage_kWh"]

print("mean :", np.mean(kwh))
print("std :", np.std(kwh))
print("Max :", np.max(kwh))
print(df.describe())
print("*" * 50 )
print(df["Load_Type"].value_counts())
print(df.groupby("Load_Type")["Usage_kWh"].mean())