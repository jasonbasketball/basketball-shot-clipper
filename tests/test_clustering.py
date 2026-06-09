"""同一人聚类测试。"""
from src.services.clustering import cluster_clip_embeddings


def test_cluster_clip_embeddings_groups_nearby_vectors():
    clips = [
        {"clip_id": "clip-1", "embedding": [0.0, 0.0]},
        {"clip_id": "clip-2", "embedding": [0.1, 0.1]},
        {"clip_id": "clip-3", "embedding": [5.0, 5.0]},
    ]

    grouped = cluster_clip_embeddings(clips, distance_threshold=0.5)

    assert grouped["clip-1"] == grouped["clip-2"]
    assert grouped["clip-3"] != grouped["clip-1"]
