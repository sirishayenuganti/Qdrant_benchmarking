
from qdrant_client import QdrantClient
from importlib.metadata import version

COLLECTION_NAME = "openscholar_research"

client = QdrantClient(url="http://localhost:6333")

print("========== QDRANT CONFIGURATION ==========")

print("Qdrant client version:", version("qdrant-client"))

info = client.get_collection(COLLECTION_NAME)

print("\nCollection:", COLLECTION_NAME)
print("Points count:", info.points_count)
print("Indexed vectors count:", info.indexed_vectors_count)
print("Collection status:", info.status)

print("\n--- HNSW Configuration ---")
print(info.config.hnsw_config)

print("\n--- Optimizer Configuration ---")
print(info.config.optimizer_config)

print("\n--- Quantization Configuration ---")
print(info.config.quantization_config)

print("\n========== INSPECTION COMPLETE ==========")

client.close()
