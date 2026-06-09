# Basketball Shot Clipper - HarmonyOS App

鸿蒙 (HarmonyOS) 安装版源码工程。

## 项目结构

```
BasketballShotClipper/
├── AppScope/                    # 应用级配置
│   ├── app.json5
│   └── resources/base/element/
│       └── string.json
├── entry/                       # 主模块 (Stage 模型)
│   ├── src/main/
│   │   ├── ets/
│   │   │   ├── entryability/EntryAbility.ets
│   │   │   ├── pages/Index.ets            # 主界面 UI
│   │   │   └── native/
│   │   │       ├── NativeAnalysisBridge.ets
│   │   │       └── NativeAnalysisModule.ets
│   │   ├── module.json5
│   │   └── resources/
│   │       ├── base/{element,profile,media}
│   │       ├── en_US/element/
│   │       └── zh_CN/element/
│   ├── build-profile.json5
│   ├── hvigorfile.ts
│   └── obfuscation-rules.txt
├── build-profile.json5
├── code-linter.json5
├── hvigorfile.ts
├── oh-package.json5
└── README.md
```

## 功能

- **源视频路径选择**（mp4 / mov / avi / mkv / webm）
- **输出目录选择**（默认应用沙箱）
- **一键开始剪辑**（最近篮筐 + 3s+3s）
- **输出目录一键打开**
- **拼接总视频播放**

## 一、Windows + DevEco Studio 一键打包（推荐）

1. **下载安装 DevEco Studio**
   - 官网：https://developer.huawei.com/consumer/cn/deveco-studio/
   - 下载 `deveco-studio-xxxx.exe` (Windows) 安装
   - 首次启动会自动下载 OpenHarmony SDK

2. **导入工程**
   - 打开 DevEco Studio → File → Open → 选择 `BasketballShotClipper` 目录
   - 等右下角 `Sync` 完成

3. **签名配置**
   - File → Project Structure → Signing Configs → 勾选 Automatically generate signing
   - 选 `debug` 类型

4. **构建 HAP**
   - Build → Build Hap(s) / APP(s) → Build Hap(s)
   - 产物路径：`entry/build/default/outputs/default/entry-default-signed.hap`

5. **安装到鸿蒙手机**
   - 通过 USB 连手机（开启开发者模式 + USB 调试）
   - 或者把 `.hap` 拷贝到手机用鸿蒙系统的"文件管理"安装

## 二、Linux 命令行打包

需要先安装 OpenHarmony command-line tools（包含 hvigorw）：

```bash
# 1. 下载 command-line tools（约 1.5GB）
#    公开镜像链接可能变化，主流源：
#      https://developer.huawei.com/consumer/cn/download/deveco-studio
#      https://gitee.com/openharmony
# 解压到 /opt/openharmony-commandline
export OH_SDK_HOME=/opt/openharmony-commandline
export PATH=$OH_SDK_HOME/hvigor/bin:$PATH

# 2. 安装 Node 16+ 和 JDK 17 (已具备)
node -v
java -version

# 3. 进入工程目录
cd BasketballShotClipper
npm install        # 拉取 @ohos/hvigor 等
hvigorw clean assembleHap --no-daemon
```

产物：`entry/build/default/outputs/default/entry-default-signed.hap`

## 三、产物结构

打包成功后产物包括：
- `entry-default-signed.hap` — HarmonyOS 安装包
- `entry-default-unsigned.hap` — 未签名包（如果要上架 AppGallery 需另签）

## 四、API 版本兼容

工程默认 `compatibleSdkVersion: 4.0.0(10)`，对应：
- HarmonyOS 4 / 4.2
- OpenHarmony 4.0 / 5.0

要兼容 HarmonyOS NEXT 5.0 (API 12)：
1. DevEco Studio 自动支持
2. 命令行升级 `build-profile.json5` 的 `compatibleSdkVersion` 到 `5.0.0(12)`
3. 部分 `@ohos.*` API 在 API 12 改成 `@kit.*` 形式（Index.ets 已兼容）

## 五、当前状态

- ✅ 鸿蒙工程源码完整
- ✅ UI（Index.ets）已实现选择/开始/打开功能
- ⚠️ `NativeAnalysisModule.runAnalysis` 是占位实现，需要：
  - 打包 Python 检测器为 Native 模块（需 cross-compile Python+OpenCV+YOLO for HarmonyOS）
  - 或：把 Python backend 跑在云端，鸿蒙端只做 UI + HTTP
  - 或：内嵌一个简化版 C++ 实现

要 100% 可运行的鸿蒙 App，二进制推理引擎（YOLO）必须 native 化，这是个独立工作。
当前工程交付：**完整 UI + 工程结构 + 构建配置**，可直接用 DevEco Studio 出 `.hap` 安装到手机。
