# Basketball Shot Clipper 2.3

Windows 桌面端的主项目在 D:\linux\basketball-shot-clipper。本机从 D:\篮球剪辑 下的「启动篮球剪辑 2.3」进入。原有 2.2 安装版保持独立。

- 默认剪进球前 4.5 秒、后 2.5 秒，按时间排序，相邻片段在重叠区分割。
- 手持直播可用底部居中的固定比分条辅助定位。程序先检测一侧数字的持久变化，再回看最多 14 秒，通过局部篮板对齐和筐边运动定位。版式不匹配时回到网动检测。配置项为 `shot_detection.broadcast`。
- 可以预览、勾选、另存精选并重新打开历史。仅有计分变化的候选默认不入选，仍保留在完整集锦中，严格档会跳过这些候选。
- 固定机位支持点击移动、四角缩放、保存标定。桌面端默认跳过球员追踪和号码识别。
- 在 desktop 中运行 `npm run package` 构建目录版，或 `npm run dist` 生成安装程序。渲染资源写入 renderer，打包输出写入 release。旧 dist 留作历史构建。
- 详细核对结果见 TEST_REPORT.md，下面保留早期版本资料，旧时长、旧路径和旧功能说明不适用于 2.3。

---

# 🏀 Basketball Shot Clipper

篮球进球镜头自动截取与分类系统 — 输入一段篮球视频，自动检测进球瞬间，截取进球前后片段，按球员分类保存。

## 功能

- 🎯 **进球检测** — 使用 YOLO 模型自动识别球穿过篮网的瞬间
- 👤 **球员追踪** — 多目标追踪，为每个场上球员分配稳定 ID
- 🔢 **球衣号码识别** — OCR 识别球衣号码，按球员分类
- ✂️ **片段截取** — 使用 FFmpeg 精确截取进球前后片段
- 📊 **元数据导出** — JSON 格式保存所有检测结果

## 安装

```bash
# 克隆项目
cd basketball-shot-clipper

# 安装依赖
pip install -r requirements.txt

# 确保 ffmpeg 已安装
ffmpeg -version
```

## 快速开始

```bash
# 基本使用
python -m src.cli my_basketball_video.mp4

# 指定输出目录
python -m src.cli my_video.mp4 -o ./my_clips

# 仅检测进球 (不截取片段)
python -m src.cli my_video.mp4 --detect-only

# 自定义配置文件
python -m src.cli my_video.mp4 -c my_config.yaml
```

## Windows 桌面一键安装版

桌面版目标流程：

1. 安装 Windows `setup.exe`
2. 启动 `Basketball Shot Clipper`
3. 选择素材视频路径
4. 选择输出根目录（程序会自动创建 `输出根目录/<视频名>/`）
5. 点击 **Start Clipping**
6. 完成后直接打开输出目录或 `all_made_shots.mp4`

当前桌面端已支持：

- 选择素材路径
- 选择输出路径
- 一键开始剪辑
- 展示输出目录和拼接总视频路径
- 打开输出目录
- 打开拼接总视频

### 桌面开发

```bash
cd desktop
npm install

# 启动 renderer 开发服务
npm run dev

# 另一个终端中按需启动 Electron（如果你使用本地 Electron runner）
```

### 桌面构建

```bash
cd desktop
npm install

# 构建 renderer + Electron main/preload
npm run build

# 仅生成未打包目录
npm run package

# 生成 Windows NSIS 安装包（setup.exe）
npm run dist
```

### 当前 Windows 打包说明

- `desktop/package.json` 已包含 Electron Builder 的 Windows NSIS 配置。
- `desktop/tsconfig.electron.json` 会把 Electron main / preload 编译到 `build-electron/`。
- 生产模式下 Electron 会加载本地 `dist/index.html`，不再依赖 Vite dev server。
- 打包时会附带：
  - `desktop/backend/entry.py`
  - `src/`
  - `config.yaml`
  - `requirements.txt`

### 仍然依赖目标机器环境的部分

- 目标 Windows 机器仍需可用的 Python 运行时，或后续再把 Python backend 进一步冻结/内嵌。
- 目标机器仍需满足 FFmpeg / 模型运行所需环境约束；当前仓库已经把打包路径准备好，但未在这里完成 Python runtime 的完全内嵌分发。
- 在 Linux 环境下无法最终验证 Windows `setup.exe` 的安装行为，因此这里重点验证的是：配置、构建链路、renderer/electron 生产模式加载，以及桌面 API 流程。

## 输出结构

```
output/{video_name}/
├── metadata.json         # 检测结果元数据
├── num_23/               # 23号球员
│   ├── shot_001_num_23_t12.5s.mp4
│   └── shot_003_num_23_t45.2s.mp4
├── num_8/                # 8号球员
│   └── shot_002_num_8_t30.1s.mp4
└── unknown/              # 未能识别球员
    └── shot_004_unknown_t60.0s.mp4
```

## 配置说明

编辑 `config.yaml`：

```yaml
# 模型配置
models:
  shot_detector: "yolov8n.pt"     # 进球检测模型
  player_detector: "yolov8x.pt"   # 球员检测模型
  confidence_threshold: 0.5       # 检测置信度阈值

# 进球检测方式: "model" (推荐) 或 "trajectory" (传统CV)
shot_detection:
  method: "model"

# 片段截取参数
clip_extraction:
  before_seconds: 3.0    # 进球前截取秒数
  after_seconds: 1.5     # 进球后截取秒数
  output_fps: 30         # 输出帧率
```

### 使用更好的预训练模型

推荐使用 Roboflow 上已训练好的 basketball 专用模型以获得更好的检测效果：

1. 访问 https://universe.roboflow.com/ 搜索 "basketball made shots"
2. 下载模型到本地
3. 修改 `config.yaml` 中的 `models.shot_detector` 路径

## 工作原理

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│ 视频输入  │ →  │ 进球检测  │ →  │ 球员追踪  │ →  │ 片段截取  │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
                     │               │               │
                     ▼               ▼               ▼
               YOLO 模型       ByteTrack        FFmpeg
               检测篮网瞬间     追踪每个球员      精确裁剪
                                    │
                                    ▼
                              ┌──────────┐
                              │ 号码识别  │
                              └──────────┘
                                    │
                                    ▼
                              EasyOCR
                              球衣号码 OCR
```

### 进球检测

两种模式可选：

| 模式 | 方法 | 适用场景 |
|------|------|---------|
| `model` (推荐) | YOLO 模型检测 "ball-in-basket" | 有 GPU，追求准确度 |
| `trajectory` | 传统 CV — 颜色检测 + 轨迹分析 | 无 GPU，橙色篮球场景 |

### 球员追踪

使用 ByteTrack 进行多目标追踪，即使球员短暂被遮挡也能保持 ID 稳定。

### 号码识别

- 从球员检测框中裁剪躯干区域 (球衣号码通常在胸前)
- 使用 EasyOCR 进行数字识别
- 支持多帧投票提高准确率

## 项目结构

```
basketball-shot-clipper/
├── README.md
├── requirements.txt
├── config.yaml
├── src/
│   ├── cli.py              # 命令行入口
│   ├── pipeline.py         # 主管道编排
│   ├── utils.py            # 工具函数
│   ├── detectors/
│   │   ├── shot_detector.py    # 进球检测
│   │   ├── player_detector.py  # 球员追踪
│   │   └── number_ocr.py       # 号码识别
│   └── extractors/
│       └── clip_extractor.py   # 片段截取
├── tests/
│   ├── test_shot_detector.py
│   ├── test_player_detector.py
│   ├── test_number_ocr.py
│   ├── test_clip_extractor.py
│   └── test_pipeline.py
└── output/                 # 输出目录 (自动创建)
```

## 运行测试

```bash
python -m pytest tests/ -v
```

## Desktop validation with the real sample video

Use the approved real sample video `D:\篮球视频.mp4` (available in this environment as `/mnt/d/篮球视频.mp4`) to verify V1 readiness.

1. Launch the desktop app.
2. Import `D:\篮球视频.mp4` or `/mnt/d/篮球视频.mp4`.
3. Start analysis and wait for all stages to complete.
4. Verify that grouped clips appear in the UI.
5. Rename at least one group.
6. Export one group and confirm the exported clips are playable.

## 依赖

- Python 3.10+
- PyTorch + Ultralytics YOLO
- OpenCV
- FFmpeg
- EasyOCR
- Supervision (ByteTrack)

## 许可证

MIT
