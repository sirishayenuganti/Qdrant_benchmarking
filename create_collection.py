
from qdrant_client import QdrantClient, models

# Connect to local Qdrant
client = QdrantClient(url="http://localhost:6333")

COLLECTION_NAME = "openscholar_research"

# Check whether collection already exists
if client.collection_exists(COLLECTION_NAME):
    print("Collection already exists!")
else:
    # Create collection
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=2048,
            distance=models.Distance.COSINE
        )
    )

    print("Collection created successfully!")

# Display collection information
info = client.get_collection(COLLECTION_NAME)

print("\nCollection information:")
print("Vector size:", info.config.params.vectors.size)
print("Distance:", info.config.params.vectors.distance)
