"""同一人聚类服务。"""
from math import dist


def cluster_clip_embeddings(
    clips: list[dict],
    distance_threshold: float = 0.6,
) -> dict[str, str]:
    """根据 embedding 距离做最小可用聚类。

    输入的 clips 需要包含:
    - clip_id: str
    - embedding: list[float]
    """
    assignments: dict[str, str] = {}
    representatives: list[tuple[list[float], str]] = []

    for clip in clips:
        clip_id = clip["clip_id"]
        embedding = clip["embedding"]
        matched_cluster_id: str | None = None

        for seed_embedding, existing_cluster_id in representatives:
            if dist(embedding, seed_embedding) <= distance_threshold:
                matched_cluster_id = existing_cluster_id
                break

        if matched_cluster_id is None:
            matched_cluster_id = f"person_{len(representatives) + 1:02d}"
            representatives.append((embedding, matched_cluster_id))

        assignments[clip_id] = matched_cluster_id

    return assignments
