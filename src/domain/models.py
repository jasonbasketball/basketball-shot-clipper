"""领域模型：分析运行、聚类分组与片段元数据。"""
from dataclasses import asdict, dataclass, field


@dataclass
class ShotClip:
    clip_id: str
    shot_index: int
    timestamp_seconds: float
    clip_path: str
    thumbnail_path: str | None = None
    cluster_id: str = "unknown"
    confidence: float | None = None
    ball_evidence: str | None = None


@dataclass
class ClusterGroup:
    cluster_id: str
    display_name: str
    clip_ids: list[str] = field(default_factory=list)


@dataclass
class AnalysisRun:
    run_id: str
    source_video: str
    display_name: str
    status: str
    total_shots: int
    output_dir: str | None = None
    concatenated_video_path: str | None = None
    clusters: list[ClusterGroup] = field(default_factory=list)
    clips: list[ShotClip] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
