
from qdrant_client import QdrantClient, models
import time

client = QdrantClient(url="http://localhost:6333")

SOURCE = "openscholar_research"
TARGET = "openscholar_sq_int8"

# 1. Check original collection
info = client.get_collection(SOURCE)

print("Original records:", info.points_count)

if info.points_count != 10500:
    raise ValueError("Original collection count is unexpected!")

# 2. Prevent accidental overwriting
if client.collection_exists(TARGET):
    raise ValueError(
        "Target collection already exists. "
        "Do not overwrite it."
    )

# 3. Create INT8 quantized collection
client.create_collection(
    collection_name=TARGET,

    vectors_config=models.VectorParams(
        size=2048,
        distance=models.Distance.COSINE
    ),

    quantization_config=models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8,
            quantile=0.99
        )
    )
)

print("\nINT8 collection created!")

# 4. Copy original records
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

    client.upload_points(
        collection_name=TARGET,
        points=[
            models.PointStruct(
                id=p.id,
                vector=p.vector,
                payload=p.payload
            )
            for p in points
        ],
        wait=True
    )

    uploaded += len(points)

    print(f"Uploaded {uploaded}/10500")

    if next_offset is None:
        break

    offset = next_offset

# 5. Verify collection
time.sleep(3)

new_info = client.get_collection(TARGET)

print("\n========== INT8 VERIFICATION ==========")
print("Collection:", TARGET)
print("Points:", new_info.points_count)
print("Indexed vectors:", new_info.indexed_vectors_count)
print("Status:", new_info.status)
print("Quantization:", new_info.config.quantization_config)

print("\nINT8 QUANTIZATION SETUP COMPLETED!")

client.close()
