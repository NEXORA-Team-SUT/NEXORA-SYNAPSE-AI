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
# 5) حوّل التاريخ لوقت حقيقي عشان نقدر نحلل بالساعة واليوم
df["timestamp"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
df["hour"] = df["timestamp"].dt.hour

# 6) متوسط الاستهلاك لكل ساعة في اليوم
print(df.groupby("hour")["Usage_kWh"].mean())

# 7) أيام الأسبوع مقابل الويك إند
print(df.groupby("WeekStatus")["Usage_kWh"].mean())

# 8) أعلى 5 قراءات
print(df.nlargest(5, "Usage_kWh")[["timestamp", "Usage_kWh", "Load_Type"]])

print(np.percentile(df["Usage_kWh"], 95))
