"""命令行入口"""
import argparse
import sys
from pathlib import Path
from .pipeline import BasketballShotClipper
from .services.analysis_service import AnalysisService


def main():
    parser = argparse.ArgumentParser(
        description="🏀 篮球进球镜头自动截取与分类系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理单个视频
  python -m src.cli video.mp4

  # 指定输出目录
  python -m src.cli video.mp4 -o ./my_clips

  # 指定配置文件
  python -m src.cli video.mp4 -c my_config.yaml

  # 仅检测进球 (不截取片段)
  python -m src.cli video.mp4 --detect-only

输出结构:
  output/{video_name}/
  ├── metadata.json        # 检测结果元数据
  ├── num_23/              # 23号球员的进球片段
  │   ├── shot_001.mp4
  │   └── shot_003.mp4
  ├── num_8/               # 8号球员的进球片段
  │   └── shot_002.mp4
  └── unknown/             # 未能识别球员的进球
      └── shot_004.mp4
        """,
    )
    parser.add_argument(
        "video",
        help="输入视频文件路径",
    )
    parser.add_argument(
        "-o", "--output",
        help="输出目录 (默认: output/{视频名}/)",
    )
    parser.add_argument(
        "-c", "--config",
        default="config.yaml",
        help="配置文件路径 (默认: config.yaml)",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="仅检测进球，不截取片段",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="安静模式，减少输出",
    )

    args = parser.parse_args()

    # 检查视频文件
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"❌ 错误: 视频文件不存在 — {args.video}")
        sys.exit(1)

    # 检查配置文件
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"❌ 错误: 配置文件不存在 — {args.config}")
        sys.exit(1)

    print(f"🏀 篮球进球镜头截取与分类系统")
    print(f"   视频: {video_path}")
    print(f"   配置: {config_path}")
    print()

    try:
        clipper = BasketballShotClipper(str(config_path))

        if args.detect_only:
            # 仅检测模式
            print("检测进球中...")
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            events = clipper.shot_detector.detect_video(
                str(video_path), fps, sample_every=1,
            )
            print(f"\n✅ 检测完成! 共发现 {len(events)} 个进球:")
            for i, e in enumerate(events):
                print(
                    f"   #{i+1}: "
                    f"帧={e.frame_idx}, "
                    f"时间={e.timestamp:.1f}s, "
                    f"置信度={e.confidence:.2%}"
                )
        else:
            # 完整处理
            result = clipper.process(
                str(video_path),
                output_dir=args.output,
                progress_callback=(
                    None if args.quiet
                    else lambda phase, cur, tot: print(
                        f"  [{phase}] {cur}/{tot}"
                    )
                ),
            )

            print(f"\n✅ 处理完成!")
            print(f"   进球数: {len(result['shot_events'])}")
            print(f"   截取片段: {len(result['output_paths'])}")
            print(f"   元数据: {result['metadata_path']}")

            summary = AnalysisService(str(config_path)).build_summary(
                source_video=str(video_path),
                analysis_run=result["analysis_run"],
            )
            print(f"\n   分组结果:")
            for cluster in summary["clusters"]:
                print(f"     {cluster['displayName']}: {len(cluster['clipIds'])} 个片段")

    except FileNotFoundError as e:
        print(f"❌ 错误: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n⚠ 用户中断")
        sys.exit(130)
    except Exception as e:
        print(f"❌ 处理出错: {e}")
        raise


if __name__ == "__main__":
    main()
