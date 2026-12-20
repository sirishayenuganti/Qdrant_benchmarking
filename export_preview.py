import pandas as pd

# Preview the research dataset
df = pd.read_parquet("cs_pes2o_10500.parquet")
df.head(100).to_csv("dataset_preview.csv", index=False)

# Preview the embeddings file
emb = pd.read_parquet("embeddings.parquet")
emb.head(100).to_csv("embeddings_preview.csv", index=False)

print("Both CSV previews created successfully!")