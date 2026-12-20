
from qdrant_client import QdrantClient, models

SOURCE = "openscholar_research"
TARGET = "openscholar_float16"

client = QdrantClient(url="http://localhost:6333")

# 1. Check original collection
info = client.get_collection(SOURCE)

print("Original points:", info.points_count)

if info.points_count != 10500:
    raise ValueError("Original collection count is incorrect!")

# 2. Prevent overwriting
if client.collection_exists(TARGET):
    raise SystemExit(
        f"{TARGET} already exists. Stop to avoid overwriting."
    )

# 3. Create Float16 collection
client.create_collection(
    collection_name=TARGET,
    vectors_config=models.VectorParams(
        size=2048,
        distance=models.Distance.COSINE,
        datatype=models.Datatype.FLOAT16
    ),
    hnsw_config=models.HnswConfigDiff(
        m=16,
        ef_construct=100
    )
)

print("\nFloat16 collection created!")

# 4. Copy existing vectors and metadata
offset = None
uploaded = 0
batch_size = 128

while True:

    points, next_offset = client.scroll(
        collection_name=SOURCE,
        offset=offset,
        limit=batch_size,
        with_payload=True,
        with_vectors=True
    )

    if not points:
        break

    copied_points = [
        models.PointStruct(
            id=p.id,
            vector=p.vector,
            payload=p.payload
        )
        for p in points
    ]

    client.upload_points(
        collection_name=TARGET,
        points=copied_points,
        wait=True
    )

    uploaded += len(points)

    print(f"Uploaded {uploaded}/10500")

    if next_offset is None:
        break

    offset = next_offset

# 5. Verify
new_info = client.get_collection(TARGET)

print("\n========== FLOAT16 VERIFICATION ==========")
print("Collection:", TARGET)
print("Points:", new_info.points_count)
print("Indexed vectors:", new_info.indexed_vectors_count)
print("Status:", new_info.status)
print("Vector configuration:", new_info.config.params.vectors)

print("\nFLOAT16 COLLECTION CREATED SUCCESSFULLY!")

client.close()
