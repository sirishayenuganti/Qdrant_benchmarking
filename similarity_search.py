
import pandas as pd
import numpy as np

from qdrant_client import QdrantClient

# 1. Connect to Qdrant
client = QdrantClient(url="http://localhost:6333")

COLLECTION = "openscholar_research"

# 2. Load existing embeddings
embeddings = pd.read_parquet("embeddings.parquet")

# 3. Select one existing embedding as the test query
query_row = embeddings.iloc[0]

query_vector = np.asarray(
    query_row["embedding"],
    dtype=np.float32
)

original_id = str(query_row["id"])

print("Query original ID:", original_id)
print("Query vector dimensions:", len(query_vector))

# 4. Perform similarity search
results = client.query_points(
    collection_name=COLLECTION,
    query=query_vector.tolist(),
    limit=5,
    with_payload=True,
    with_vectors=False
).points

# 5. Display search results
print("\n========== SEARCH RESULTS ==========")

for rank, result in enumerate(results, start=1):

    payload = result.payload or {}

    print(f"\nRank: {rank}")
    print("Original ID:", payload.get("id"))
    print("Title:", payload.get("title"))
    print("Research fields:", payload.get("s2fieldsofstudy"))
    print("Similarity score:", result.score)

print("\n========== SEARCH COMPLETED ==========")
