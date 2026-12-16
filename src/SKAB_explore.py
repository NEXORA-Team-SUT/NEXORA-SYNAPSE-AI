import pandas as pd
import numpy as np 

df = pd.read_csv(r"D:/lol/UNIVERSTY/level3/Project1/Dataset/github/NEXORA-SYNAPSE-AI/data/raw/skab/valve1/0.csv")


# print(df.head())
# print(df.shape)
# print(df.info())
print(df.isna().sum())