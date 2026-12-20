
from qdrant_client import QdrantClient

COLLECTION = "openscholar_research"

# Connect to local Qdrant
client = QdrantClient(url="http://localhost:6333")

print("\n========== QDRANT VERIFICATION ==========\n")

# 1. Check collection existence
exists = client.collection_exists(COLLECTION)
print("Collection exists:", exists)

if not exists:
    raise SystemExit("ERROR: Collection not found!")

# 2. Get collection information
info = client.get_collection(COLLECTION)

print("\n--- Collection Information ---")
print("Status:", info.status)
print("Points count:", info.points_count)
print("Indexed vectors count:", info.indexed_vectors_count)
print("Segments count:", info.segments_count)
print("Optimizer status:", info.optimizer_status)

# 3. Get exact point count
count = client.count(
    collection_name=COLLECTION,
    exact=True
)

print("\nExact point count:", count.count)

# 4. Retrieve three sample records
points, next_offset = client.scroll(
    collection_name=COLLECTION,
    limit=3,
    with_payload=True,
    with_vectors=False
)

print("\n--- Sample Records ---")

for i, point in enumerate(points, start=1):
    payload = point.payload or {}

    print(f"\nRecord {i}")
    print("Qdrant Point ID:", point.id)
    print("Original ID:", payload.get("id"))
    print("Title:", payload.get("title"))
    print("Research fields:", payload.get("s2fieldsofstudy"))

print("\n========== VERIFICATION COMPLETE ==========")
