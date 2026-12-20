import requests
import subprocess

BASE_URL = "http://localhost:6333"
COLLECTIONS = ["openscholar_research", "openscholar_sq_int8"]

print("\n========== COLLECTION STORAGE & MEMORY ==========")

# 1. Get exact disk footprint per collection from Qdrant storage directory
for name in COLLECTIONS:
    # Check point count from collection API
    info = requests.get(f"{BASE_URL}/collections/{name}").json()["result"]
    points = info.get("points_count", 0)
    indexed = info.get("indexed_vectors_count", 0)

    # Check actual disk size inside container
    du_out = subprocess.check_output(
        ["docker", "exec", "qdrant", "du", "-sb", f"/qdrant/storage/collections/{name}"]
    ).decode().split()[0]
    disk_mb = int(du_out) / (1024 ** 2)

    # Check quantized vs raw vector files specifically
    print(f"\nCollection: {name}")
    print(f"  Points: {points} (Indexed: {indexed})")
    print(f"  Total Disk Size: {disk_mb:.2f} MB")

# 2. Check Qdrant Prometheus metrics for RAM / RSS & mmap usage
metrics_text = requests.get(f"{BASE_URL}/metrics").text
print("\n--- Qdrant Process Memory (/metrics) ---")
for line in metrics_text.splitlines():
    if any(k in line for k in ["memory_active_bytes", "memory_resident_bytes", "memory_allocated_bytes"]) and not line.startswith("#"):
        metric_name, val = line.split()[:2]
        print(f"  {metric_name}: {float(val) / (1024**2):.2f} MB")

print("\n--- Live Docker Container Memory ---")
subprocess.run(["docker", "stats", "qdrant", "--no-stream", "--format", "table {{.Name}}\t{{.MemUsage}}\t{{.MemPerc}}"])
