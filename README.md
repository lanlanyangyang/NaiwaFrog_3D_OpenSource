# 奶蛙 · 第九版

个人用 Blender 程序化建模的非商用社区二创学习作品。模型使用顶点色，带 21 个蒙皮骨骼关节、35 个 Morph Target 和 7 段动作。表情包括大笑、憋笑、眨眼与八向视线，另有尾部、肘肩与步态修形。

![第九版 Blender 自渲染预览](preview/第九版.png)

| 动作 | 用途 |
| --- | --- |
| `idle` | 待机 |
| `walk` / `run` | 行走 / 跑步 |
| `laugh` / `stifle` | 大笑 / 憋笑 |
| `stumble` | 踉跄 |
| `palm_fist` | 上掌下拳 |

[下载 GLB](https://media.githubusercontent.com/media/lanlanyangyang/NaiwaFrog_3D_OpenSource/main/models/%E5%A5%B6%E8%9B%99.glb) · [下载 Blender 工程](https://media.githubusercontent.com/media/lanlanyangyang/NaiwaFrog_3D_OpenSource/main/models/%E5%A5%B6%E8%9B%99%C2%B7%E5%BC%95%E6%93%8E%E4%BF%AE%E8%AE%A2.blend) · [全角度预览 HTML](preview/全角度预览.html)

### 本地预览与复现

安装 Git LFS 和 Blender 5.2.4，确保 `blender` 可从终端启动。在仓库根目录运行以下命令。用浏览器打开本地 `preview/全角度预览.html` 可以离线旋转查看模型。

```sh
git lfs pull
blender -b --factory-startup --python-exit-code 1 -P scripts/check_naiwa.py -- "models/奶蛙.glb"
blender -b --factory-startup --python-exit-code 1 -P scripts/build_naiwa.py -- --out build --preview
```

生成器在 `build/` 写入 GLB、引擎修订版 Blender 文件和预览图。发布的 GLB 保留了第九版实机校准法线，程序化全量重建使用几何法线烘焙，二者可有数值差异。

### 授权与权利方联系

作者以 CC BY-NC 4.0 许可分享本人可授权的建模、脚本和自渲染内容。转载和修改请注明出处及所作改动，仅限非商用。原形象及其他第三方权利归相应权利方。权利方如对展示或分发有异议，请在 [GitHub Issues](https://github.com/lanlanyangyang/NaiwaFrog_3D_OpenSource/issues) 提供涉及内容、权利说明及联系途径。收到权利方异议将立即下架相关内容并跟进处理。

[许可说明](LICENSE)
