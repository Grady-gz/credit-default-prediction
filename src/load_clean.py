import pandas as pd
df = pd.read_csv("/content/credit.csv")
print(df.shape)
print(df.isna().sum().sum())
df = df.drop(columns=["ID"])
print(df.shape)