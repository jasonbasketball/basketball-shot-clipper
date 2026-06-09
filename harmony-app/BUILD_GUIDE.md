# HarmonyOS Build Guide

## 方案 A：DevEco Studio（最简单）

1. **下载 DevEco Studio**
   ```
   https://developer.huawei.com/consumer/cn/deveco-studio/
   ```
2. 安装 → 启动 → 等它自己下载 OpenHarmony SDK
3. File → Open → 选 `BasketballShotClipper` 目录
4. File → Project Structure → Signing Configs → 勾选 `Automatically generate signing`
5. Build → Build Hap(s) / APP(s) → Build Hap(s)
6. 产物：`entry/build/default/outputs/default/entry-default-signed.hap`

## 方案 B：命令行打包

依赖：
- Java 17
- Node 16+
- hvigorw + OpenHarmony SDK

下载源（任选其一）：

```bash
# 方案 B1: 官方下载页
https://developer.huawei.com/consumer/cn/download/

# 方案 B2: OpenHarmony 仓库
git clone https://gitee.com/openharmony/commandline_tools
```

下载后：
```bash
export OH_SDK_HOME=/path/to/commandline_tools
export PATH=$OH_SDK_HOME/hvigor/bin:$PATH
cd BasketballShotClipper
npm install
hvigorw clean assembleHap --no-daemon
```

## 方案 C：跳过打包，直接拿源码

如果只想拿到完整源码：
```bash
ls -la /root/basketball-shot-clipper/harmony-app/BasketballShotClipper/
```

复制整个 `BasketballShotClipper` 目录到 Windows，用 DevEco Studio 打开。
