
import pandas as pd
import numpy as np
import uuid

from qdrant_client import QdrantClient, models

# 1. Read existing files
data = pd.read_parquet("cs_pes2o_10500.parquet")
embeddings = pd.read_parquet("embeddings.parquet")

print("Dataset records:", len(data))
print("Embedding records:", len(embeddings))

# 2. Validate IDs
if data["id"].duplicated().any():
    raise ValueError("Duplicate IDs in dataset")

if embeddings["id"].duplicated().any():
    raise ValueError("Duplicate IDs in embeddings")

if set(data["id"]) != set(embeddings["id"]):
    raise ValueError("Dataset and embedding IDs do not match")

print("IDs successfully matched!")

# 3. Match vectors to dataset records
vector_map = dict(zip(embeddings["id"], embeddings["embedding"]))

# 4. Connect to Qdrant
client = QdrantClient(url="http://localhost:6333")

COLLECTION = "openscholar_research"

# 5. Clean missing and nested values
def clean_value(v):
    if v is None:
        return None

    if isinstance(v, dict):
        return {
            str(k): clean_value(val)
            for k, val in v.items()
        }

    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean_value(item) for item in v]

    if isinstance(v, np.generic):
        v = v.item()

    if pd.isna(v):
        return None

    return v


# 6. Prepare and upload records in batches
batch_size = 128

for start in range(0, len(data), batch_size):

    batch = data.iloc[start:start + batch_size]
    points = []

    for _, row in batch.iterrows():

        original_id = str(row["id"])

        vector = np.asarray(
            vector_map[row["id"]],
            dtype=np.float32
        )

        if vector.shape != (2048,):
            raise ValueError(
                f"Invalid vector dimension for {original_id}"
            )

        # Convert original ID into a stable UUID
        point_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, original_id)
        )

        # Store original research information
        payload = row.to_dict()
        payload["id"] = original_id

        # Clean payload values
        payload = {
            k: clean_value(v)
            for k, v in payload.items()
        }

        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector.tolist(),
                payload=payload
            )
        )

    client.upload_points(
        collection_name=COLLECTION,
        points=points
    )

    print(
        f"Uploaded {min(start + batch_size, len(data))}"
        f" / {len(data)}"
    )

print("\nUpload completed!")

# 7. Verify records
info = client.get_collection(COLLECTION)

print("Total points in Qdrant:", info.points_count)
