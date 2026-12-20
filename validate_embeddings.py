
import pandas as pd
import numpy as np

df = pd.read_parquet("embeddings.parquet")

print("Total records:", len(df))

# Check embedding dimensions
vectors = np.array(df["embedding"].tolist())

print("Vector shape:", vectors.shape)
print("Vector dimensions:", vectors.shape[1])

# Check missing and invalid values
print("Missing vectors:", df["embedding"].isna().sum())
print("All values finite:", np.isfinite(vectors).all())

# Check duplicate IDs
print("Duplicate IDs:", df["id"].duplicated().sum())

# Check vector data type
print("Vector dtype:", vectors.dtype)

# Display one vector
print("First vector:", vectors[0][:10])
