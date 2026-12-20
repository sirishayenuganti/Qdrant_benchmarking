
import time
import numpy as np
import pandas as pd
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

BASELINE = "openscholar_research"
TARGET = "openscholar_float16"

QUERY_COUNT = 500
TOP_K = 5
WARMUP = 20

# Load embeddings
data = pd.read_parquet("embeddings.parquet")

queries = np.asarray(
    data["embedding"].head(QUERY_COUNT).tolist(),
    dtype=np.float32
)

def search(collection, vector):
    result = client.query_points(
        collection_name=collection,
        query=vector.tolist(),
        limit=TOP_K,
        with_payload=False,
        with_vectors=False
    )
    return [str(p.id) for p in result.points]


def benchmark(collection):
    for q in queries[:WARMUP]:
        search(collection, q)

    latencies = []
    results = []

    start_total = time.perf_counter()

    for i, q in enumerate(queries):
        start = time.perf_counter()
        ids = search(collection, q)
        latencies.append((time.perf_counter() - start) * 1000)
        results.append(ids)

        if (i + 1) % 100 == 0:
            print(f"{collection}: {i+1}/500")

    total = time.perf_counter() - start_total

    return {
        "latencies": np.array(latencies),
        "results": results,
        "total": total,
        "qps": len(queries) / total
    }


print("Benchmarking Float32...")
original = benchmark(BASELINE)

print("\nBenchmarking Float16...")
compressed = benchmark(TARGET)

# Recall@5
recalls = []

for a, b in zip(original["results"], compressed["results"]):
    recalls.append(
        len(set(a) & set(b)) / len(set(a)) if a else 1.0
    )

lat = compressed["latencies"]

print("\n========== FLOAT16 RESULTS ==========")
print("Average latency:", round(np.mean(lat), 3), "ms")
print("Median latency:", round(np.median(lat), 3), "ms")
print("P95 latency:", round(np.percentile(lat, 95), 3), "ms")
print("P99 latency:", round(np.percentile(lat, 99), 3), "ms")
print("QPS:", round(compressed["qps"], 2))
print("Recall@5:", round(np.mean(recalls) * 100, 2), "%")
print("=====================================")

client.close()
