# 科研线 · 遥感场景图生成（SGG）

三峡大学 · 王文彬老师课题组（学习阶段）

## 这个仓库的定位

**不是**组内项目的代码仓库，是**我自己的学习与复现记录**：
跑通公开基线、记录环境问题、做小规模对照实验、写失败分析。

## 计划内容

| 阶段 | 内容 | 状态 |
|---|---|---|
| W1–W5 | 论文阅读表（20 篇目标） | 进行中（**8 / 20**） |
| W7–W11 | STAR 基线：环境问题、指标、可视化 | **进行中**（W7 环境跑通：264 张测试图，0.81 s/img） |
| W13–W15 | 变量实验 + 失败分析 | 未开始 |
| W18–W21 | VLM vs 专用模型（开放词表 / 云雾退化条件） | 未开始 |

## 进度

| 周 | 内容 | 产出 |
|---|---|---|
| **W1** | 仓库与环境 | 仓库建立；`requirements.txt`（33 个包，含 torch 2.14.1 CPU）；本机与 L20 环境实测，记录实机与文档的四处不一致 |
| **W2** | PyTorch 训练循环 | 手写 CIFAR-10 分类脚本，不依赖训练框架：8000 张 / 3 轮 / 全 CPU，用时 15.1 秒，验证准确率 **53.10%**（随机基线 10%）；权重保存后重载复测结果与最后一轮一致 |
| **W3** | CNN 与目标检测 | YOLO 推理跑通（`bus.jpg` 1080×810 检出 6 个目标）；读完 TorchVision 的 Faster R-CNN 微调流程；产出对比笔记：单阶段 vs 两阶段六项差异、Faster R-CNN 五步、IoU/NMS/anchor/mAP 四个概念、失败案例三条、遥感 OBB 差异；论文表由 4 篇补至 **6 篇** |
| **W3** | STAR 精读 | 读完全文五个部分：数据集构建（219,120 张图 / 48 类目标 / 58 类关系）、评价指标（MR@K / mMR@K / HMR@K，K 取 1500/2000）、CAC 三级级联、消融实验、局限；论文阅读表第 3 条由「摘要」升级为「**精读**」 |
| **W4** | Transformer 与 self-attention | 手写 self-attention（纯 numpy，约 190 行，含数值稳定 softmax、缩放点积注意力、单头与多头、正弦位置编码、causal mask 及断言校验）；实测 $B{=}2$、$T{=}5$、$d_{model}{=}16$、$h{=}4$ 时权重每行和为 1、causal mask 下上三角权重为 0；产出 Transformer block 数据流图，逐层标注张量形状并说明各组件的设计理由 |
| **W4** | IMP 引言 | 读 IMP（CVPR 2017）引言：SGG 输出三元组 `&lt;subject, predicate, object&gt;`，同一对目标可对应不同关系（`man feeding horse` vs `man standing by horse`），场景图由 RNN 迭代传递消息；对照 STAR 说明大幅面影像为什么必须先做配对剪枝 |
| **W5** | CS231n assignment 1 | 手写 kNN / SVM / Softmax / 两层神经网络四个分类器（纯 numpy）：kNN 三种距离实现（向量化快约 25 倍）、SVM 与 Softmax 的 naive 版与向量化版梯度校验到浮点精度、两层网络训练 120 轮达到 36.6\%（线性 SVM 36.5\%）；记录了从 8.2\% 到 36.6\% 的完整调参曲线 |
| **W5** | DOTA 数据集 | 读原论文（CVPR 2018）：2{,}806 图 / 15 类 / 188{,}282 实例 / 8 自由度四边形标注 / 单图约 4000×4000；写清旋转框的必要性以及与 STAR 在任务层级上的差别；论文表补至 8 篇 |
| **W6** | STAR 跑通清单 | 读官方仓库四份文档（README / INSTALL / DATASET / 环境文件），整理「跑通它需要什么」：Python 3.8.20 + torch 1.7.1+cu110 + mmcv 1.6.0/mmcv-full 1.7.1/mmdet 2.26.0、mmrotate 源码装、cocoapi 与 apex 需编译；数据 1,273 张、标注 h5 + dicts json、权重与 Glove 在 HuggingFace；列出官方自己承认的三个坑（见 `STAR跑通清单.md`） |
| **W7** | Prompt 工程 | 同一批 20 条摘要 × 3 版 prompt（共 60 次调用，temperature 0）：v1 无约束 0/20 可解析、454.6 token；v2 加 system 字段约束 20/20、298.4 token（少 34%）；v3 加 few-shot 无增益、367.9 token |
| **W7** | STAR 环境与第一张推理 | L20 上建 py3.8.20 环境：torch 1.7.1+cu110、mmcv-full 1.7.1、mmdet 2.26.0、mmrotate 0.3.2、maskrcnn_benchmark 编译、cuda-nvcc 11.4、gcc 9.5；`Only_test True` 跑完 **264 张测试图，4 分 19 秒（0.81 s/img）**，输出 eval_results.pytorch（3.3 GB）与 visual_info.json（首图 269 框） |

## 论文阅读表

**6 / 20**：2 篇综述 + STAR（精读）+ AUG + Faster R-CNN + FPN。

## L20 服务器（2026-11-09 实测）

| 项 | 结果 |
|---|---|
| GPU | **3 张 NVIDIA Tesla L20**，各 46068 MiB（合计 138 GB） |
| `torch.cuda.is_available()` | **True**，`device_count` = **3** |
| 环境 | `~/venv/sgg`（Python 3.12.7，`torch 2.5.1+cu121`） |
| 矩阵乘 | 10 次 4096×4096 = **0.055 s** |

本机为 AMD 780M 核显，`torch.cuda.is_available()` 返回 False，与服务器结果构成对照。详见 `L20环境/` 与 `environment/环境说明.md`。

## 目录

```
论文阅读表.md        20 篇论文阅读表（当前 6/20）
STAR跑通清单.md      W6 清单 + W7 实测回填：环境/数据/权重/评测入口与踩坑记录
L20环境/
  环境快照-20261109.txt    显卡 / torch / CUDA / 磁盘实测记录
  05-tmux断线重连-实测.txt  三条独立 SSH 连接的断线验证
environment/
  requirements.txt   本机环境快照（33 个包，torch 2.14.1 CPU）
  环境说明.md        本机实测 + L20 实测 + 实机与文档的四处不一致
```

## 安全红线

- **不放**：STAR 数据集的原始数据（先确认协议）、组内 PPT、老师未发表论文细节、服务器地址与账号
- **不放**：模型权重（`.gitignore` 已覆盖 `*.pt` / `*.pth` / `*.safetensors`）
- **只放**：公开代码的复现记录、自己跑出来的指标、自己的分析

## 说明

本仓库仅用于学习记录。组内正式项目代码不在此处。
