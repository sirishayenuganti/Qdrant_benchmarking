
import pandas as pd

files = [
    "cs_pes2o_10500.parquet",
    "embeddings.parquet"
]

for filename in files:
    print("\n==========", filename, "==========")

    df = pd.read_parquet(filename)

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nData types:")
    print(df.dtypes)
    print("\nFirst 2 rows:")
    print(df.head(2).to_string())
