
import time
import numpy as np
import pandas as pd
from qdrant_client import QdrantClient

# Configuration
client = QdrantClient(url="http://localhost:6333")

COLLECTIONS = [
    "openscholar_research",
    "openscholar_sq_int8"
]

EMBEDDINGS_FILE = "embeddings.parquet"
QUERY_COUNT = 500
TOP_K = 5
WARMUP = 20

# 1. Load query embeddings
data = pd.read_parquet(EMBEDDINGS_FILE)

query_vectors = np.array(
    data["embedding"].head(QUERY_COUNT).tolist(),
    dtype=np.float32
)

print("Query vectors:", len(query_vectors))
print("Vector dimensions:", query_vectors.shape[1])

# 2. Check collection counts
for name in COLLECTIONS:
    info = client.get_collection(name)
    print(
        f"{name}: Points={info.points_count}, "
        f"Status={info.status}, "
        f"Indexed={info.indexed_vectors_count}"
    )

# 3. Search function
def search(collection, vector):

    result = client.query_points(
        collection_name=collection,
        query=vector.tolist(),
        limit=TOP_K,
        with_payload=False,
        with_vectors=False
    )

    return [str(point.id) for point in result.points]


# 4. Benchmark function
def benchmark(collection):

    print(f"\nBenchmarking: {collection}")

    # Warm-up
    for vector in query_vectors[:WARMUP]:
        search(collection, vector)

    latencies = []
    all_results = []

    start_total = time.perf_counter()

    for i, vector in enumerate(query_vectors):

        start = time.perf_counter()

        results = search(collection, vector)

        elapsed = (time.perf_counter() - start) * 1000

        latencies.append(elapsed)
        all_results.append(results)

        if (i + 1) % 100 == 0:
            print(f"Completed {i + 1}/{QUERY_COUNT}")

    total_time = time.perf_counter() - start_total

    qps = QUERY_COUNT / total_time

    return {
        "collection": collection,
        "average_latency": np.mean(latencies),
        "median_latency": np.median(latencies),
        "p95_latency": np.percentile(latencies, 95),
        "p99_latency": np.percentile(latencies, 99),
        "qps": qps,
        "total_time": total_time,
        "results": all_results
    }


# 5. Run both benchmarks
baseline = benchmark(COLLECTIONS[0])
int8 = benchmark(COLLECTIONS[1])

# 6. Calculate Recall@5
recalls = []

for original, compressed in zip(
    baseline["results"], int8["results"]
):
    original_set = set(original)
    compressed_set = set(compressed)

    recall = (
        len(original_set & compressed_set) / len(original_set)
        if original_set else 1.0
    )

    recalls.append(recall)

recall_at_5 = np.mean(recalls) * 100

# 7. Display results
print("\n========== INT8 BENCHMARK RESULTS ==========")

for result in [baseline, int8]:

    print(f"\nCollection: {result['collection']}")
    print(f"Total time: {result['total_time']:.4f} seconds")
    print(f"Average latency: {result['average_latency']:.3f} ms")
    print(f"Median latency: {result['median_latency']:.3f} ms")
    print(f"P95 latency: {result['p95_latency']:.3f} ms")
    print(f"P99 latency: {result['p99_latency']:.3f} ms")
    print(f"QPS: {result['qps']:.2f}")

print("\nINT8 Recall@5:", f"{recall_at_5:.2f}%")
print("============================================")

# 8. Save results
summary = []

for result in [baseline, int8]:

    summary.append({
        "Collection": result["collection"],
        "Average Latency (ms)": result["average_latency"],
        "Median Latency (ms)": result["median_latency"],
        "P95 Latency (ms)": result["p95_latency"],
        "P99 Latency (ms)": result["p99_latency"],
        "QPS": result["qps"]
    })

pd.DataFrame(summary).to_csv(
    "int8_benchmark_results.csv",
    index=False
)

print("\nResults saved to int8_benchmark_results.csv")

client.close()
