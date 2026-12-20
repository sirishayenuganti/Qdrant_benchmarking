
from qdrant_client import QdrantClient, models

# Connect to local Qdrant
client = QdrantClient(url="http://localhost:6333")

# Create a collection
client.create_collection(
    collection_name="research_papers",
    vectors_config=models.VectorParams(
        size=4,
        distance=models.Distance.COSINE
    )
)

# Insert sample records
client.upsert(
    collection_name="research_papers",
    points=[
        models.PointStruct(
            id=1,
            vector=[0.1, 0.2, 0.3, 0.4],
            payload={
                "title": "Machine Learning",
                "domain": "AI"
            }
        ),
        models.PointStruct(
            id=2,
            vector=[0.2, 0.3, 0.4, 0.5],
            payload={
                "title": "Deep Learning",
                "domain": "AI"
            }
        )
    ]
)

# Search similar vectors
results = client.query_points(
    collection_name="research_papers",
    query=[0.1, 0.2, 0.3, 0.4],
    limit=2
)

for point in results.points:
    print(point.id, point.score, point.payload)
