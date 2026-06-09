@Entry
@Component
struct Index {
  @State videoUri: string = '';
  @State outputDir: string = '';
  @State isProcessing: boolean = false;
  @State progressText: string = 'Ready';
  @State totalShots: number = 0;
  @State currentClipIndex: number = 0;
  @State resultMessage: string = '';
  @State concatenatedVideoPath: string = '';
  @State clipsList: string[] = [];

  private pickerController: Object = null;

  build() {
    Column() {
      // Header
      Row() {
        Text('🏀 Basketball Shot Clipper')
          .fontSize(20)
          .fontWeight(FontWeight.Bold)
          .layoutWeight(1)
        Text(`HarmonyOS`)
          .fontSize(11)
          .fontColor('#999')
      }
      .width('100%')
      .padding(16)
      .backgroundColor('#0F4C81')

      // Source video picker
      Column() {
        Text('1. Source Video')
          .fontSize(14)
          .fontWeight(FontWeight.Medium)
          .alignSelf(ItemAlign.Start)
          .margin({ top: 16, bottom: 8 })

        Text(this.videoUri || 'No video selected')
          .fontSize(12)
          .fontColor('#666')
          .width('100%')
          .padding(8)
          .backgroundColor('#F4F4F4')
          .borderRadius(6)
          .maxLines(2)
          .textOverflow({ overflow: TextOverflow.Ellipsis })

        Button('Choose Video')
          .width('100%')
          .margin({ top: 8 })
          .onClick(() => this.chooseVideo())
      }
      .width('100%')
      .padding({ left: 16, right: 16 })

      // Output directory picker
      Column() {
        Text('2. Output Directory')
          .fontSize(14)
          .fontWeight(FontWeight.Medium)
          .alignSelf(ItemAlign.Start)
          .margin({ top: 16, bottom: 8 })

        Text(this.outputDir || 'Default: app sandbox')
          .fontSize(12)
          .fontColor('#666')
          .width('100%')
          .padding(8)
          .backgroundColor('#F4F4F4')
          .borderRadius(6)
          .maxLines(2)
          .textOverflow({ overflow: TextOverflow.Ellipsis })

        Button('Choose Output Folder')
          .width('100%')
          .margin({ top: 8 })
          .onClick(() => this.chooseOutputDir())
      }
      .width('100%')
      .padding({ left: 16, right: 16 })

      // Start button
      Button(this.isProcessing ? 'Processing...' : 'Start Clipping')
        .width('90%')
        .height(48)
        .margin({ top: 24 })
        .backgroundColor(this.canStart() ? '#0F4C81' : '#CCCCCC')
        .enabled(this.canStart() && !this.isProcessing)
        .onClick(() => this.startClipping())

      // Progress
      Column() {
        Text(this.progressText)
          .fontSize(14)
          .margin({ top: 16 })
        if (this.totalShots > 0) {
          Text(`Shots detected: ${this.totalShots}`)
            .fontSize(13)
            .fontColor('#0F4C81')
            .margin({ top: 8 })
        }
      }
      .width('100%')
      .padding({ left: 16, right: 16 })

      // Result actions
      if (this.clipsList.length > 0) {
        Column() {
          Text('Results')
            .fontSize(14)
            .fontWeight(FontWeight.Medium)
            .alignSelf(ItemAlign.Start)
            .margin({ top: 16, bottom: 8 })

          Text(`Output: ${this.outputDir}`)
            .fontSize(11)
            .fontColor('#666')
            .maxLines(2)
            .textOverflow({ overflow: TextOverflow.Ellipsis })
            .width('100%')
            .margin({ bottom: 8 })

          Button('Open Output Folder')
            .width('100%')
            .margin({ top: 4 })
            .onClick(() => this.openOutputFolder())

          Button('Play Review Video')
            .width('100%')
            .margin({ top: 8 })
            .backgroundColor('#2E7D32')
            .onClick(() => this.playReviewVideo())

          Text(`Clips: ${this.clipsList.length}`)
            .fontSize(11)
            .fontColor('#666')
            .margin({ top: 8 })
        }
        .width('100%')
        .padding({ left: 16, right: 16 })
      }

      Blank()

      // Footer note
      Text('Only the nearest hoop shots. Each clip = 3s before + 3s after.')
        .fontSize(10)
        .fontColor('#999')
        .padding(12)
    }
    .width('100%')
    .height('100%')
    .backgroundColor('#FFFFFF')
  }

  private canStart(): boolean {
    return this.videoUri.length > 0
  }

  private async chooseVideo() {
    // Pick video file using picker
    try {
      const picker = new picker.DocumentViewPicker();
      const result: string[] = await picker.select({
        bundleName: 'com.huawei.hmsapp.himovie',
        mode: picker.DocumentSelectMode.SINGLE,
        maxCount: 1,
        fileSuffixFilters: ['视频|.mp4,.mov,.avi,.mkv,.webm']
      });
      if (result && result.length > 0) {
        this.videoUri = result[0];
        this.resultMessage = '';
      }
    } catch (e) {
      this.resultMessage = `Pick video error: ${JSON.stringify(e)}`;
    }
  }

  private async chooseOutputDir() {
    try {
      const picker = new picker.DocumentViewPicker();
      const result: string[] = await picker.select({
        bundleName: '',
        mode: picker.DocumentSelectMode.FOLDER,
        maxCount: 1
      });
      if (result && result.length > 0) {
        this.outputDir = result[0];
      }
    } catch (e) {
      this.resultMessage = `Pick output error: ${JSON.stringify(e)}`;
    }
  }

  private async startClipping() {
    if (!this.canStart() || this.isProcessing) return;
    this.isProcessing = true;
    this.progressText = 'Starting analysis...';
    this.resultMessage = '';
    this.clipsList = [];

    // Call native analysis module
    try {
      const result: AnalysisResult = await nativeBridge.runAnalysis(this.videoUri, this.outputDir);
      this.totalShots = result.totalShots;
      this.progressText = `Done. ${result.totalShots} shots.`;
      this.concatenatedVideoPath = result.concatenatedVideoPath;
      this.clipsList = result.clips;
      this.resultMessage = 'Success';
    } catch (e) {
      this.progressText = 'Failed';
      this.resultMessage = `Error: ${JSON.stringify(e)}`;
    } finally {
      this.isProcessing = false;
    }
  }

  private async openOutputFolder() {
    try {
      await nativeBridge.openPath(this.outputDir);
    } catch (e) {
      this.resultMessage = `Open folder error: ${JSON.stringify(e)}`;
    }
  }

  private async playReviewVideo() {
    if (!this.concatenatedVideoPath) {
      this.resultMessage = 'No review video yet';
      return;
    }
    try {
      await nativeBridge.playVideo(this.concatenatedVideoPath);
    } catch (e) {
      this.resultMessage = `Play error: ${JSON.stringify(e)}`;
    }
  }
}

interface AnalysisResult {
  totalShots: number
  concatenatedVideoPath: string
  clips: string[]
}
