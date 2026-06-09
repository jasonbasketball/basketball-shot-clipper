import { NativeAnalysisModule } from '../native/NativeAnalysisModule';

export const nativeBridge: AnalysisBridge = new NativeAnalysisModule();

export interface AnalysisBridge {
  runAnalysis(videoPath: string, outputDir: string): Promise<AnalysisResult>;
  openPath(path: string): Promise<void>;
  playVideo(path: string): Promise<void>;
}

export interface AnalysisResult {
  totalShots: number;
  concatenatedVideoPath: string;
  clips: string[];
}
