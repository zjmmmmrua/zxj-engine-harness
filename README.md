# 智训引擎 r7：独立试验候选

## 来源、协议与变更
本候选基于r5，从平台给出的官方父检查点真实续训。沿用MLP架构与父检查点、输入语义及Adam状态；不重新初始化其他模型替代baseline，不读取隐藏数据或标签。SDK1.0.5，contest.harness.workspace.v2。A分类，B/C回归；每轮真实调用平台Qwen/Qwen3.8-27B，读历史、实验、依据结果选择或回滚。每个epoch仍保存公开验证最佳检查点及其优化器状态，C仍保留训练工况分位分组防退步门控。

变更：C首轮预算120降为80epoch；A首轮最低预算48降为24epoch；学习率和B策略保持r5实现。

## 本地公开集证据
公开验证RMSE越低越好：r4为50.954312；r5为50.639816；本候选为50.823940，MAE为35.991455。
C首轮预算减少三分之一、A首轮最低预算减半，不等于整场CPU成本等比例减少。固定有效回复回放的A首轮F1=0.7371174988，与r4同值；真实模型决策/漂移仍可能不同。

已完成此候选C首轮2核4GiB Linux容器协议回放：真实训练、候选上传、保存状态、选中产物及预测，结果与独立公开集探针吻合。只验证1轮，没有冒称十轮或真实PyTRiO验证。A/B未修改的部分沿用r4/r5已有验证；r7额外做过A首轮原生协议回放。公开验证用于测量和选型，不参加梯度、标准化或分组阈值拟合；运行不依赖metadata或样本ID。已重复使用公开验证选型，真实隐藏漂移流和分数待平台试运行，不能承诺30分。

## 提交材料
镜像标签：zxj-best-checkpoint:20261130-r7。单个Linux/amd64未压缩docker-save TAR。固定源码分支：https://github.com/zjmmmmrua/zxj-engine-harness/tree/r7-20261130 。使用本候选TAR与本说明，不能混用其他版本。
训练记录项目：https://swanlab.cn/@zjmmmm/zxj-engine/v1/59vihb/overview 。本地回放证据随包提供，须与平台结果分开记录，不能将旧实验当成本候选真实网关结果。
入口：python3 /app/harness.py describe、train、predict；预测加载平台指定产物。镜像不含API Key、训练数据或预训练检查点。

TAR SHA256：8e3149279bcf0b5db1ee51f029b9a77df8b2bafffdbe479bb87866abfdc3b0f6
训练主文件SHA256：83b4f7cc610894695aaa14e505844d0e622d591969f8eabdf8fef086a00dd6e3

## 时间与使用
这只是待平台比较的实验版本。18:00要求完成正式运行，版本号更高不表示得分更高；不要为了用完剩余试运行次数而耽误正式评测。不自动发起平台试运行或正式评测。

复建：先docker load本队r4 TAR，再docker build --platform linux/amd64 -t zxj-team:r7 源码。基底为本地r4镜像，不是公开Docker Hub镜像。官方数据/父模型由比赛平台提供。
