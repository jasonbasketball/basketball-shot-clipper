import { copyFileSync, mkdirSync, readdirSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import process from "node:process";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const desktopRoot = resolve(scriptDir, "..");
const distDir = resolve(desktopRoot, "dist");

const targetDir = process.platform === "win32"
  ? "D:\\BasketballShotClipper_builds"
  : "/mnt/d/BasketballShotClipper_builds";

const installers = readdirSync(distDir)
  .filter((name) => name.toLowerCase().endsWith(".exe"))
  .map((name) => {
    const fullPath = join(distDir, name);
    return {
      name,
      fullPath,
      mtimeMs: statSync(fullPath).mtimeMs,
    };
  })
  .sort((a, b) => b.mtimeMs - a.mtimeMs);

if (installers.length === 0) {
  throw new Error(`No installer .exe found in ${distDir}`);
}

mkdirSync(targetDir, { recursive: true });

const latestInstaller = installers[0];
const targetPath = join(targetDir, latestInstaller.name);
copyFileSync(latestInstaller.fullPath, targetPath);

console.log(`Copied installer to ${targetPath}`);
