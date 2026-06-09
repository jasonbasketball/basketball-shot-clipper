import UIAbility from '@ohos.app.ability.UIAbility';
import hilog from '@ohos.hilog';
import window from '@ohos.window';

export default class EntryAbility extends UIAbility {
  onCreate(want, launchParam) {
    hilog.info(0x0000, 'BasketballShotClipper', 'EntryAbility onCreate');
  }

  onDestroy() {
    hilog.info(0x0000, 'BasketballShotClipper', 'EntryAbility onDestroy');
  }

  onWindowStageCreate(windowStage: window.WindowStage) {
    hilog.info(0x0000, 'BasketballShotClipper', 'EntryAbility onWindowStageCreate');
    windowStage.loadContent('pages/Index', (err) => {
      if (err.code) {
        hilog.error(0x0000, 'BasketballShotClipper', 'loadContent failed: %{public}s', JSON.stringify(err));
        return;
      }
      hilog.info(0x0000, 'BasketballShotClipper', 'loadContent ok');
    });
  }

  onWindowStageDestroy() {
    hilog.info(0x0000, 'BasketballShotClipper', 'EntryAbility onWindowStageDestroy');
  }

  onForeground() {
    hilog.info(0x0000, 'BasketballShotClipper', 'EntryAbility onForeground');
  }

  onBackground() {
    hilog.info(0x0000, 'BasketballShotClipper', 'EntryAbility onBackground');
  }
}
