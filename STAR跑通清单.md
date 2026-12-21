# STAR 跑通清单：在 L20 上从零到第一组指标，缺哪几样

> 依据：官方仓库 `Zhuzi24/SGG-ToolKit` 的 README / INSTALL.md / DATASET.md / SGG_ToolKit_environment.yml（原文已存档在本地 W6 目录 `02-star\`），以及 STAR 论文（TPAMI 2025, arXiv 2406.09410）。
> 抓取说明：GitHub 直连超时，README 与配置文件经镜像取得；**L20 上尚未实际安装**，标「待核对」的条目以那天在服务器上的输出为准。

---

## 一、一句话

**代码与标注能拿到，真正的卡口是三个老版本库的编译链**：`torch 1.7.1+cu110`、`mmcv-full 1.7.1`（与 `mmcv 1.6.0` 并存）、以及需要改 `setup.py` 才能装上的 `apex`。数据反而是最省事的一环——组内已有整包，拷过来即可。

---

## 二、环境矩阵（照抄官方 `SGG_ToolKit_environment.yml`）

| 组件 | 版本 | 出处 |
|---|---|---|
| Python | 3.8.20 | yml 第 79 行 |
| PyTorch | 1.7.1+cu110 | INSTALL.md「pip install torch==1.7.1+cu110」 |
| torchvision / torchaudio | 0.8.2+cu110 / 0.7.2 | yml 第 154 行、INSTALL.md |
| numpy | 1.23.5 | yml 第 124 行（**不能升到 2.x**） |
| mmcv / mmcv-full | 1.6.0 / 1.7.1 | yml 第 119–120 行（两个都要，见坑 1） |
| mmdet | 2.26.0 | yml 第 121 行 |
| mmrotate | 仓库内 `mmrote_RS/`，源码安装 | INSTALL.md「cd mmrote_RS … pip install -v -e .」 |
| 其他 | ipython scipy h5py ninja yacs cython matplotlib tqdm opencv-python overrides shapely ipdb；torch-geometric 2.0.4、torch-scatter 2.0.7、torch-sparse 0.6.9 | INSTALL.md |
| 编译依赖 | cocoapi、apex（`--cuda_ext --cpp_ext` 会限版本，需改 setup.py） | INSTALL.md |

CUDA 侧：cu110 意味着驱动要能跑 11.0 的老 wheel；L20 的 595.91 驱动向下兼容，但 **GPU 卡型是 Ada/Blackwell 架构时，1.7.1 的预编译 wheel 可能缺对应该算力的 kernel**——这条是待实测风险，不是结论。

---

## 三、代码与数据

| 项 | 位置 | 备注 |
|---|---|---|
| 主工具链 | `github.com/Zhuzi24/SGG-ToolKit` | 约 30 个 OBD、10 个 SGG 方法 |
| 纯检测分支 | `STAR-MMRotate`（yangxue0827）、`STAR-MMDetection`（Zhuzi24） | 只做 OBB/HBB 检测时用 |
| 数据 | HuggingFace `datasets/Zhuzi24/STAR`；另有百度网盘 / Google Drive 镜像 | 图像按 TRAIN/VAL/TEST 分开下，需合并成一个 `STAR_img` |
| 图像总数 | **1,273 张** | DATASET.md 原文「Contains all images, total 1273」——与论文和组内目录的说法一致 |
| 标注 | `STAR-SGG-with-attri.h5`、`STAR-SGG-dicts-with-attri.json` | 与 `STAR_img` 同级放进 `STAR_SGG/` |
| 路径配置 | `maskrcnn_benchmark/config/paths_catalog.py` **第 10 行** | 改成 `yourpath/STAR_SGG/`，这是最容易忘的一步 |
| 权重 | HF `Zhuzi24/STAR_OBJ_REL_WEIGHTS`：`HBB_swin_L_OBD.pth` / `OBB_swin_L_OBD.pth`、Glove 文件、以及 RPCM 三档（PredCls/SGCls/SGDet） | 权重放 `Pretrained_Obj/`，Glove 解压到 `SGG-ToolKit/` 根 |

目录长这样（DATASET.md）：

```
STAR_SGG/
├── STAR_img                    # 1273 张，合并后的全量
├── STAR-SGG-with-attri.h5
└── STAR-SGG-dicts-with-attri.json
```

---

## 四、跑起来的两条命令

训练（README「Examples of the Running Command」）：

```bash
export CUDA_VISIBLE_DEVICES=2
python3 tools/relation_train_net.py \
  --config-file "configs/e2e_relation_X_101_32_8_FPN_1x_trans_base.yaml" \
  --mm_config "configs/RSOBB/STAR_obb_predcls_sgcls.py" \
  --mm_weight "Pretrained_Obj/OBB_swin_L_OBD.pth" \
  MODEL.ROI_RELATION_HEAD.USE_GT_BOX True \
  MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL True \
  MODEL.ROI_RELATION_HEAD.PREDICTOR RPCM \
  Type "Large_RS_OBB" \
  filter_method "PPG"
```

只评测：把权重路径给 `--mm_weight`，加 `Only_test True test_outpath "$path"`，仍跑 `relation_train_net.py`。

指标口径：检测 mAP、关系 PredCls/SGCls/SGDet 三档（`METRICS.md`）。

---

## 五、L20 上「已具备 / 需安装 / 需申请」

| 项 | 状态 | 依据 |
|---|---|---|
| GPU（2×L20 48GB） | 已具备 | W3 实测 `device_count=3`、驱动 595.91.07 |
| `/home/yjr` 空间 | 需确认 | 上期实测 `/home` 剩 2.8 T，装 5–10 G 环境够 |
| `/data2/yjr` | 已具备 | 5.5 T 几乎全空 |
| 组内 STAR 整包（`/data/hsf/data/benchmark`、`/data/cyh/benchmark`） | **已实测（2026-12-21）** | 两份各 **142 GB**；其中 `STAR_img` **120 GB / 1,273 张**、三份权重 4.0 + 4.7 + 4.7 = **13.4 GB**、glove 4.8 GB、标注与属性 JSON 65–297 MB。已 rsync 到 `/data2/yjr/STAR_SGG` |
| conda 环境（py3.8 + torch1.7.1+cu110） | 需安装 | 约 5–10 G |
| mmcv-full / mmdet / mmrotate 编译 | 需安装 | 需要 gcc 与 CUDA 头文件；缺什么向学长申请 |
| cocoapi / apex 编译 | 需安装 | apex 要改 setup.py |
| 预训练权重与 Glove | 需下载 | HF 直连慢，走镜像或让组内拷一份 |

---

## 六、三个已知的坑（官方 INSTALL.md 自己列的）

1. `AssertionError: MMCV==1.7.1 is used but incompatible. Please install mmcv>=1.4.5, <=1.6.0` → 补装 `mmcv==1.6.0`，与 `mmcv-full==1.7.1` 并存。
2. `mmrotate.egg-link ... does not match installed location` → 删掉 `mmrotate.egg-info` 重新源码安装。
3. 跑 HBB 类型时必须用仓库自带的 `lib_mmdet/mmdet` **替换** 环境里的 `site-packages/mmdet`，否则检测分支对不上。

---

## 七、没做和没验的

- L20 上**没有实际安装**：本清单是"照文档整理"的版本，`待核对` 项以服务器输出为准。
- **本周的交付边界**：只交这份清单。装环境、拷数据、跑第一张图都属于下周（W7），本周不动服务器。
- `SGG-ToolKit` 代码未 clone 到本地（本机无 GPU，clone 下来也跑不了训练）。
- 组内那份 benchmark 的四个容量数字，在下周拷数据前用 `ls` / `du -sh` 核对后回填。
