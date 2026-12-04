# WSGR Equipment Match Model — 战舰少女R装备识别模型

[战舰少女R装备识别](https://github.com/Lannes4396/zjsnr-equip-find) 模型训练代码，目标检测使用 YOLO26n，图像分类使用 MobileNetV4-conv-small。

本仓库为个人制作的装备识别工具，训练代码开源，不对识别效果作任何保证。

---

## 1. 数据集

下载数据集（从[舰R百科](https://www.zjsnrwiki.com/)下载）：

```bash
python scripts/build_dataset.py
```

将会下载装备贴图 `/data/library/icons512/` 和装备信息表 `data/library/equip.json`，并划分验证集 `data/library/split.json`。

此外可以解包游戏资源获得`Equip_L_`的装备贴图和`M_NORMAL_`的舰船贴图，放到`/data/library/`的`icons131`和`ship_M`文件夹下。

## 2. 环境

建议使用 conda 或 uv 虚拟环境安装依赖，训练及测试前先激活所用虚拟环境。

在 Python 3.12、PyTorch 2.15（XPU）下完成训练，其他环境未测试。依赖见 `/requirements.txt`，PyTorch 需手动安装。

## 3. 训练

超参数与训练配置在 `/configs/detect.yaml` 和 `/configs/classify.yaml` 中，请自行调整。

训练目标检测模型：

```bash
# 训练目标检测模型
python src/detect/train.py

# 训练图像分类模型
python src/classify/train.py
```

## 4. 测试

模型训练只使用合成数据。若需评估真实图像上的结果，在训练完成后将图像置于 `/data/real`，再运行测试脚本。默认读取配置文件中训练目录下的 `best.pt`，也可通过 `-D` 与 `-C` 指定权重。

```bash
# --conf：目标检测阈值，0~1，低于该阈值的检测框忽略
python src/test.py --conf 0.8
```

测试脚本为 `/data/real` 下每张图像绘制检测与分类结果，输出到 `/out/Images/`，用于检查模型训练结果。

### 测试集

构建测试集时，在网页中加载导出的 ONNX 权重，读取图像并修改标注，完成后选择「导出为测试集」，置于 `/data/test/` 下：

```
test/
├── cells/          目标检测切分结果
├── labels/         检测框标注文件
├── pages/          原始图像文件
└── cells_gt.json   装备分类标注
```

测试集文件存在时，在 YAML 配置中将 `real_eval.enable` 设为 `true`，训练时即可检查模型在真实数据上的表现。

**测试集不用于调参。**

## 5. 导出

默认读取配置文件中训练目录下的 `best.pt`。

```bash
python scripts/export.py                    # 三项全部导出
python scripts/export.py --detect           # 只导检测 ONNX
python scripts/export.py --classify         # 只导分类 ONNX
python scripts/export.py --bin              # 只导库（classify.onnx 缺失或与权重不一致时先重导）
```

模型更新后重跑此命令，库向量与 ONNX 保持一致。

## 6. 许可

本仓库代码按 [MIT](LICENSE) 提供；舰R百科的资源为 **CC BY-NC-SA** 协议。

模型使用了 Ultralytics YOLO26n（[AGPL-3.0](LICENSE-AGPL-3.0)）和 MobileNetV4-conv-small（[Apache-2.0](LICENSE-APACHE-2.0)）。

### 游戏美术素材

`data/textures/`、`data/scene/` 的贴图与图像，以及脚本下载的装备图标与装备信息表 `data/library/equip.json`，均来自《战舰少女R》，版权归游戏权利方，仅用于本项目的训练与测试，不在本仓库代码许可证的覆盖范围内。使用这些素材需遵守其权利方的要求；本项目与游戏权利方无从属或合作关系。
