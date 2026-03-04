# 论文笔记：基于聚类降采样与深度孪生自注意力网络 (CBU-DSSAN)

> **A Fault Diagnosis Framework for Gas Turbines under Highly Imbalanced Data**
> 
> **Paper Title**: Highly imbalanced fault diagnosis of gas turbines via clustering-based downsampling and deep siamese self-attention network
> 
> **Journal**: Advanced Engineering Informatics, Vol. 54, 2022
> 
> **DOI**:[10.1016/j.aei.2022.101725](https://doi.org/10.1016/j.aei.2022.101725)
> 
![](https://img.shields.io/badge/DOI-10.1016%2Fj.aei.2022.101725-blue) ![](https://img.shields.io/badge/Status-Published-success) ![](https://img.shields.io/badge/Topic-Fault_Diagnosis-orange)

## 目录
- [1. 研究背景](#1-研究背景)
- [2. CBU-DSSAN方法核心架构](#2-cbu-dssan方法核心架构)
  - [2.1 数据层：基于聚类的降采样算法 (CBU)](#21-数据层基于聚类的降采样算法-cbu)
  - [2.2 模型层：深度孪生自注意力网络 (DSSAN)](#22-模型层深度孪生自注意力网络-dssan)
- [3. 实验设计与数据处理](#3-实验设计与数据处理)
- [4. 结论](#4-结论)
- [文献来源](#文献来源)

---

## 1. 研究背景

燃气轮机是航空器和工业领域的核心设备。在实际运行中，由于其具有极高的可靠性，历史监测数据中绝大多数为正常状态数据，故障数据极其稀少。这种数据分布构成了典型的“极度不平衡数据”（Highly Imbalanced Data）。

在不平衡数据下，传统的深度学习分类模型倾向于将更多的注意力集中在多数类（正常样本）上。因为模型即使将所有输入都预测为正常，依然能获得很高的整体准确率。这会导致故障样本的漏诊率急剧上升。

此外，微小故障样本在特征空间中往往与正常样本存在高度重叠（Class Overlapping），常规的分类边界难以将它们有效区分。传统的时间序列模型在处理多维监测数据时，也面临时间相关性提取不充分的问题。因此，论文提出了一种结合数据层和模型层优化的诊断框架——CBU-DSSAN。

<div align="center">
  <img width=80% src="https://github.com/user-attachments/assets/eef40418-dccd-46aa-9401-3b31421346f8" >
  <p><em>图1 (a) 传统特征空间中的样本分布 (b) 聚类降采样后的正常聚类中心与故障样本 (c) 采用 CBU-DSSAN 映射到特征空间后的样本分布二维示意图</em></p>
</div>

## 2. CBU-DSSAN方法核心架构

<div align="center">
  <img width=80% src="https://github.com/user-attachments/assets/d26cbe4f-3717-48d3-a85b-6554b9d0697d" >
  <p><em>图2 CBU-DSSAN 故障诊断框架整体流程图</em></p>
</div>

该方法由两部分主要技术构成：用于平衡数据的聚类降采样（CBU），以及用于特征提取与分类的深度孪生自注意力网络（DSSAN）。

### 2.1 数据层：基于聚类的降采样算法 (CBU)

应对数据不平衡最直观的方法是对多数类进行降采样（减少正常样本数量）。但传统的随机降采样容易丢失关键的代表性信息。

论文采用基于K-means聚类的降采样策略。具体过程为：
1. 仅对海量的正常样本进行聚类分析，将其划分为多个簇（Cluster）。
2. 提取每个簇的中心点（Cluster Center）作为正常样本的代表。
3. 将这些代表性的正常样本与稀少的故障样本合并，构成一个新的、类别平衡的训练集。

这种做法在降低正常样本绝对数量的同时，保留了正常状态下的核心数据分布特征。

### 2.2 模型层：深度孪生自注意力网络 (DSSAN)

在获得平衡的数据集后，模型需要解决样本重叠和特征提取的问题。DSSAN模块包含两个核心机制：

**1. 孪生网络架构（Siamese Network）**
区别于传统模型直接对单一样本进行分类，孪生网络接收“成对样本”作为输入。模型在训练时的目标是判断这对样本是否属于同一类别。
通过引入对比损失函数（Contrastive Loss），模型在训练过程中会将同类样本在特征空间中拉近，将不同类别的样本推远。这种机制能够有效扩大正常样本与故障样本在特征空间中的距离，从而缓解类别重叠带来的误判问题。

**2. 自注意力机制（Self-Attention Mechanism）**
燃气轮机的监测数据是典型的多维时间序列。作为孪生网络的特征提取模块，自注意力网络（SANet）能够同时对不同位置和不同维度的数据点进行全局关注。通过多头自注意力机制（Multi-head Self-Attention），模型可以更全面地捕捉数据在时间维度上的依赖关系和演变规律。

## 3. 实验设计与数据处理

研究使用了某亚洲航空公司的真实航班运行数据。考虑到直接测量的参数会受到环境和推力的干扰，实验选取了由原始设备制造商（OEM）转换后的基线偏差值作为特征参数，主要包括：
* 排气温度裕度（EGTM）
* 排气温度偏差（DEGT）
* 核心机转速偏差（DN2）
* 燃油流量偏差（DFF）

针对时间序列特性，实验采用了滑动窗口方法来构建样本，并使用五折交叉验证来消除单次实验的随机性。数据集包含了984个正常样本，以及少量的排气温度指示故障（EIF）和总温传感器指示故障（TSIF）样本。

**表1 燃气轮机数据集样本数量汇总表**
| 数据标签 | 训练集样本数 | 测试集样本数 | 样本总数 |
| :--- | :--- | :--- | :--- |
| 正常 (Normal) | 787 | 197 | 984 |
| 排气温度指示故障 (EIF) | 30 | 8 | 38 |
| 总温传感器指示故障 (TSIF) | 20 | 5 | 25 |

## 4. 结论

通过对比主流的深度网络（如ConvNet, RNN, LSTM, GRU）以及常规重采样方法（SMOTE过采样、普通聚类降采样），实验得出了客观的性能数据：

1. **准确率提升**：在平衡准确率（Balanced Accuracy，综合考量各类别的识别率）指标上，CBU-DSSAN达到了92.26%，明显优于单独的基线模型以及结合了其他采样策略的对照组。
2. **特征分离效果**：二维特征可视化（t-SNE）显示，传统模型提取的特征空间中，故障样本与正常样本混杂严重。而在CBU-DSSAN提取的特征空间内，不同类别的样本展现出了清晰的边界，验证了孪生网络对比损失的有效性。
3. **推理效率**：虽然孪生网络的结构较为复杂，但经过训练后，对单个测试样本的推理时间约为1.33毫秒，完全能够满足工业场景下实时监测的要求。

该方法说明，在处理极度不平衡且存在类别重叠的工业故障数据时，将数据级的数据压缩（保留代表性）与算法级的距离度量学习（拉大类间距）相结合，是一条切实可行的路径。

## 文献来源

**Title**: Highly imbalanced fault diagnosis of gas turbines via clustering-based downsampling and deep siamese self-attention network

**Journal**: Advanced Engineering Informatics

**DOI**: 10.1016/j.aei.2022.101725
