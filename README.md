# 良乡空气质量联动预测

基于北京房山良乡地区逐小时空气质量与气象数据，分析六种污染物与时间、温度、湿度的（滞后）关系，建立多污染物协同预测模型并换算 AQI，为校园户外活动安排提供前瞻性建议。

## 问题背景

空气质量直接影响校园生活与户外活动安排。PM2.5、PM10、O₃、NO₂、SO₂、CO 的浓度既受排放源变化影响，也受温度、湿度等气象条件制约，且气象影响往往存在滞后（扩散、光化学反应、颗粒物吸湿增长）。围绕三个问题展开：① 解释单一污染物与时间、温度、湿度的关系；② 建立六种污染物协同变化的预测模型；③ 将预测转换为空气质量等级，为良乡校区同学安排活动提供建议。

## 数据

- 2026-01-01 ～ 03-31 逐小时数据（清理重复时刻/重复表头/缺失小时后得到 **2160 条**完整记录）
- 六种污染物浓度 + 温度 + 相对湿度

## 方法与结果

**滞后相关分析**：PM2.5 与温度的最强相关出现在 **12 小时滞后**（r = 0.4835）；PM10 于 15 小时滞后（r = 0.3533）；O₃ 与温度即时正相关，CO 与温度即时负相关。

**联动预测**（多模型对比）：季节性朴素 / Ridge 滞后 / 仅气象 VAR / 联合 VAR / 周期残差混合 VAR / **稀疏 VAR（L1 正则）**。
- 数据存在强 24 小时周期锁相，季节性朴素模型平均 MAE 0.5544 已是强基线；
- 周期残差混合 VAR 通过多变量联合建模提取污染物间扰动传递机制（颗粒物同源性、光化学反应），消融实验相比独立模型 MAE 改进 **71.43%**；
- **稀疏 VAR** 自动筛选显著交叉滞后项：平均 MAE 降至 **0.7103**（较标准 VAR(2) 降低 5.65%），平均 R² 达 **0.9945**；
- 按 HJ 633—2026 换算 AQI，测试集数值 MAE **0.5017**；全期以良～轻度污染为主，首要污染物主要为 PM2.5。

**活动建议**：结合 12 小时温度滞后效应，当前 12 小时温度持续低于阈值时预警午后颗粒物累积风险，建议调整户外活动安排。

## 目录结构

```
├── main.tex / main.pdf     # 论文源码与成品
├── code/ src/              # 分析与建模代码
├── data/                   # 清洗前后数据
├── figures/ results/       # 图表与结果表
├── code.zip experiments.zip# 代码与实验打包
├── 4-2026年校赛第二轮A题数据.xlsx  # 原始数据
└── 运行与文件说明.md         # 复现指引
```

## 许可证 / License

本仓库中由 DylanYeung0929 有权重新授权的原创内容采用 [MITNC-1.1](LICENSE)。第三方的代码、依赖、数据集、赛题、游戏内容、图片、字体及其他素材，以及合作成果，仍适用各自的原有许可与权利声明。MITNC-1.1 是源代码可用许可证，不是 OSI 认可的开源许可证。

Original material in this repository that DylanYeung0929 has the right to relicense is available under [MITNC-1.1](LICENSE). Third-party code, dependencies, datasets, problem statements, game content, images, fonts and other materials, as well as jointly authored works, remain subject to their own licenses and rights. MITNC-1.1 is source-available, not an OSI-approved open-source license.

此前按 [MIT 许可证发布的版本](https://github.com/DylanYeung0929/liangxiang-air-quality/blob/089cc7264a15e78f73885cb12a0c3898830b6169/LICENSE)仍受其原有许可约束；本次变更不撤销既有授权。

Previously released versions under the [MIT License](https://github.com/DylanYeung0929/liangxiang-air-quality/blob/089cc7264a15e78f73885cb12a0c3898830b6169/LICENSE) remain subject to their original terms; existing grants are not revoked.
