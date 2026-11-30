# 智训引擎 Harness — 本队独立源码仓库

北京工商大学 zjmmm 队。比赛提交的可复现源码与有限范围公开集验证记录。

## 版本

此分支对应 **r4**；r4-20261130 与 r5-20261130 保存各自的固定候选，main 为最新候选。构建用的 contest_submission.py、baselines 与 contest_harness SDK 随源码提供。

来源：本队此前源码位于 https://github.com/zzt-Cu/zxj-bearing-rul/tree/r4-20261130 。这里迁移到本队有写权限的仓库，不声称重新创作官方SDK。contest_harness 1.0.5与官方基线接口来自比赛提供的SDK/公开包；保留其原文件和注释。比赛说明：https://rsi-index.115.zone/#rules 。

## 算法与边界

从平台提供的官方父检查点真实续训，保存权重及Adam优化器状态。A分类，B/C回归；输入/目标语义和架构沿用父模型，B继承现有派生特征扩展。每轮真实调用平台模型网关，引用历史、实验、选择或回滚并保存实测记录。公开验证只用于测量与选择，不并入梯度训练或拟合统计量；不访问隐藏数据/标签，不将ID、metadata用作预测输入。

r4：A/C逐epoch保存最佳检查点；B首轮保持学习率0.03的六轨迹权重平均；C首轮40epoch、学习率0.005，并保留工况分组防退步及检查点平均。

r5：在r4上只把C首轮预算40延长到120epoch，仍受墙钟预算约束且选过程最佳；A/B及C后续策略不变。r5公开对照C RMSE从50.954312降到50.639816，但并非每个FD子集都改善，资源成本上升，不能据此承诺平台分数或30/35分。

验证摘要与运行文件SHA256见 evidence/local-validation.json。固定有效回复的本地回放不是真实PyTRiO调用，也不是官方冻结漂移流；A/B的r5证据继承未改实现的r4对照，不冒称新增r5运行。

## 构建与入口

精确沿用本次容器基底：先加载本队交付的r4 docker-save TAR，然后执行本分支Dockerfile。基底是本机镜像，不是可从Docker Hub匿名下载的官方镜像。

```sh
docker load -i 智训引擎_提分候选r4_20261130.tar
docker build -f Dockerfile.rebuild --platform linux/amd64 --pull=false -t zxj-team:r4 .
docker run --rm --network none --read-only zxj-team:r4
docker save --platform linux/amd64 -o zxj-team-r4.tar zxj-team:r4
```

入口：python3 /app/harness.py describe、train、predict。依赖NumPy1.26.4、Python3.12（实际Linux镜像）；SDK1.0.5已随源码提供。只有公开源码，没有权重、数据集、API Key或TAR。官方父模型、公开数据和运行上下文由平台注入。

SwanLab项目：https://swanlab.cn/@zjmmmm/zxj-engine/v1/59vihb/overview 。具体实验必须区分候选、本地回放与平台运行，不将旧记录冒充新验证。
