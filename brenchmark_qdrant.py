
import time
import numpy as np
import pandas as pd
from qdrant_client import QdrantClient

# Connect to Qdrant
client = QdrantClient(url="http://localhost:6333")
COLLECTION = "openscholar_research"

# Load existing embeddings
df = pd.read_parquet("embeddings.parquet")

# Use 500 existing vectors as search queries
vectors = [
    np.asarray(v, dtype=np.float32).tolist()
    for v in df["embedding"].iloc[:500]
]

# Search configuration
TOP_K = 5
WARMUP = 20

print("Starting Qdrant benchmark...")
print("Total benchmark queries:", len(vectors))

# Warm-up searches (not included in measurements)
for vector in vectors[:WARMUP]:
    client.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=TOP_K
    )

# Measure search latency
latencies = []

start_time = time.perf_counter()

for vector in vectors:
    query_start = time.perf_counter()

    client.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=TOP_K
    )

    query_end = time.perf_counter()
    latencies.append((query_end - query_start) * 1000)

end_time = time.perf_counter()

# Calculate metrics
total_time = end_time - start_time

avg_latency = np.mean(latencies)
median_latency = np.median(latencies)
p95_latency = np.percentile(latencies, 95)
p99_latency = np.percentile(latencies, 99)

qps = len(vectors) / total_time

# Display results
print("\n========== QDRANT BENCHMARK RESULTS ==========")
print(f"Total queries       : {len(vectors)}")
print(f"Top K               : {TOP_K}")
print(f"Total time          : {total_time:.4f} seconds")
print(f"Average latency     : {avg_latency:.3f} ms")
print(f"Median latency      : {median_latency:.3f} ms")
print(f"P95 latency         : {p95_latency:.3f} ms")
print(f"P99 latency         : {p99_latency:.3f} ms")
print(f"QPS                 : {qps:.2f}")
print("==============================================")
