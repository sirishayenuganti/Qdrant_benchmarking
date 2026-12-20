
import requests

BASE_URL = "http://localhost:6333"

COLLECTIONS = [
    "openscholar_research",
    "openscholar_sq_int8"
]

print("\n========== COLLECTION STORAGE ==========")

for name in COLLECTIONS:
    response = requests.get(
        f"{BASE_URL}/collections/{name}"
    )
    response.raise_for_status()

    data = response.json()["result"]

    print(f"\nCollection: {name}")
    print("Points:", data.get("points_count"))
    print("Vectors count:", data.get("indexed_vectors_count"))
    print("Status:", data.get("status"))
    print("Disk data:", data.get("disk_data_size"))
    print("RAM data:", data.get("ram_data_size"))

print("\n========================================")
