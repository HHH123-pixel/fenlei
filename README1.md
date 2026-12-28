# 睡眠障碍预测——机器学习三分类项目

## 1. 项目简介

本项目使用机器学习方法，根据个人基本信息、生活习惯和生理指标，预测其睡眠障碍类别。项目是一个**监督学习三分类任务**，主要用于学习数据分析、特征工程、模型训练、模型评估、模型解释及简单 API 部署的完整流程。

预测目标 `Sleep Disorder` 包含三类：

| 标签 | 含义 |
|---|---|
| `None` | 无睡眠障碍 |
| `Insomnia` | 失眠症 |
| `Sleep Apnea` | 睡眠呼吸暂停 |

> **重要说明：** 数据集只有 374 条记录，项目结果仅用于机器学习教学和技术演示，不构成医疗诊断依据，也不能直接用于临床决策。

## 2. 数据集说明

项目使用 **Sleep Health and Lifestyle Dataset（睡眠健康与生活方式数据集）**，原始数据共 **374 行、13 列**。

主要字段如下：

| 字段 | 说明 |
|---|---|
| `Person ID` | 个体唯一编号（建模前删除） |
| `Gender` | 性别 |
| `Age` | 年龄 |
| `Occupation` | 职业 |
| `Sleep Duration` | 睡眠时长（小时） |
| `Quality of Sleep` | 睡眠质量评分 |
| `Physical Activity Level` | 身体活动水平 |
| `Stress Level` | 压力水平 |
| `BMI Category` | BMI 类别 |
| `Blood Pressure` | 血压，原始格式如 `120/80` |
| `Heart Rate` | 心率 |
| `Daily Steps` | 每日步数 |
| `Sleep Disorder` | 目标类别 |

原始数据中的 `Sleep Disorder` 空值在项目中按 `None` 处理；血压字段拆分为收缩压 `systolic_bp` 和舒张压 `diastolic_bp`；`Person ID` 不作为模型特征；BMI 中的 `Normal Weight` 统一为 `Normal`。

**数据文件：** 请准备原始 CSV 文件 `Sleep_health_and_lifestyle_dataset.csv`，并在代码的数据读取部分修改 `DATA_PATH` 为该文件的实际位置。该 CSV 数据文件需单独获取，本项目 HTML 教学文件本身不包含原始数据。

## 3. 项目流程

项目按照以下步骤完成：

1. 环境配置与随机种子固定
2. 数据读取、结构检查与描述性统计
3. 探索性数据分析（EDA）与可视化
4. 数据清洗与异常值检查
5. 划分训练集和测试集（7:3，使用分层抽样）
6. 特征工程：构造比值、风险标志和年龄分组
7. 数值特征与类别特征分别预处理
8. 使用 `Pipeline` 组合特征工程、预处理和模型
9. 比较类别不平衡处理方法
10. 特征选择
11. 建立 Dummy 基线模型
12. 对比多种分类模型
13. 使用分层 5 折交叉验证
14. 使用网格搜索和随机搜索调参
15. 概率校准
16. PR 曲线与分类阈值分析
17. 综合指标评估与错误样本分析
18. 使用特征重要性和 SHAP 解释模型
19. 检查模型公平性与鲁棒性
20. 汇总模型并选择最终模型
21. 保存模型并封装 FastAPI 服务
22. 项目总结

## 4. 使用技术

- Python
- NumPy、Pandas
- Matplotlib、Seaborn
- scikit-learn
- imbalanced-learn（SMOTE）
- XGBoost、LightGBM
- SHAP
- SciPy
- Joblib
- FastAPI、Uvicorn

## 5. 环境安装

建议使用 Anaconda 创建独立环境：

```bash
conda create -n sleep-ml python=3.10 -y
conda activate sleep-ml
```

安装项目依赖：

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm shap scipy joblib fastapi uvicorn requests jupyter
```

如果只进行数据分析和模型训练，可不安装 API 测试阶段才需要的 `requests`；如果不运行对应模型或解释代码，也可以按实际使用情况调整依赖。

## 6. 运行方式

### 方式一：使用 Jupyter Notebook

1. 安装并启动 Jupyter：

   ```bash
   jupyter notebook
   ```

2. 打开项目教学文件。
3. 找到数据读取代码，将 `DATA_PATH` 修改为本机 CSV 文件路径，例如：

   ```python
   DATA_PATH = r"D:/你的数据目录/Sleep_health_and_lifestyle_dataset.csv"
   ```

4. 确认 CSV 列名与项目代码使用的字段一致。
5. 按照项目单元格顺序运行代码。

当前提供的教学材料是 HTML 文件。如果希望在 Jupyter 中逐单元运行和编辑，建议使用原始 `.ipynb` 文件，或将代码整理到 Notebook 中；HTML 文件可用于浏览教学内容。

### 方式二：使用 Python 脚本

将 Notebook 中的代码整理为 `.py` 文件后，在项目环境中运行：

```bash
python train.py
```

请确保数据路径正确，并且当前工作目录能够访问数据文件。

## 7. 模型与评估

项目比较了决策树、随机森林、XGBoost、LightGBM、SVM 和逻辑回归等模型，并使用准确率、Macro-F1、Weighted-F1 等指标进行评估。

教学文件记录的部分实验结果如下：

| 实验 | 指标 | 结果 |
|---|---|---:|
| Dummy 基线模型 | Accuracy | 0.5841 |
| Dummy 基线模型 | Macro-F1 | 0.2458 |
| 默认模型对比 | LightGBM 测试集 Macro-F1 | 0.9243 |
| 默认模型对比 | XGBoost 测试集 Macro-F1 | 0.9243 |
| 调参随机森林（GridSearchCV） | 交叉验证 Macro-F1 | 0.8639 |
| 调参随机森林（GridSearchCV） | 测试集 Macro-F1 | 0.9103 |
| 调参随机森林（GridSearchCV） | 测试集 Accuracy | 0.9381 |

项目最终保存和部署封装的模型为网格搜索调参后的随机森林模型。模型选择同时考虑交叉验证表现、稳定性、解释性和部署便利性。不同实验环节的结果和评估口径有所区别，请以对应代码单元的输出为准。

## 8. 模型文件与 API

项目代码会创建 `model_artifacts/` 目录，保存以下文件：

```text
model_artifacts/
├── sleep_disorder_end2end.joblib   # 端到端模型流水线
├── target_label_encoder.joblib     # 标签编码器
├── meta.json                       # 模型版本、特征和评估信息
└── app.py                          # FastAPI 服务代码
```

在模型文件生成后，可在项目根目录启动 API：

```bash
uvicorn model_artifacts.app:app --reload
```

默认服务地址：

```text
http://127.0.0.1:8000
```

接口说明：

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 检查服务是否正常 |
| POST | `/predict` | 输入个人特征并返回预测类别 |

可打开 FastAPI 自动生成的接口文档：

```text
http://127.0.0.1:8000/docs
```

`/predict` 请求体字段需要与 `PersonIn` 数据模型保持一致，包括 `Gender`、`Age`、`Occupation`、`Sleep_Duration`、`Quality_of_Sleep`、`Physical_Activity_Level`、`Stress_Level`、`BMI_Category`、`systolic_bp`、`diastolic_bp`、`Heart_Rate` 和 `Daily_Steps`。

## 9. 注意事项

- 请勿将本机绝对路径直接提交到公共代码仓库，建议使用相对路径或配置文件管理数据路径。
- 训练集和测试集应严格分离；预处理、特征选择等需要拟合的步骤应放在流水线中，避免数据泄漏。
- SMOTE 等重采样操作只能在训练折内部执行。
- 小样本数据的评估结果可能存在波动，建议结合交叉验证、分类别指标和错误样本分析理解模型表现。
- 模型输出仅表示数据模式下的分类结果，不等同于医学诊断。

## 10. 项目学习目标

完成本项目后，可以实践：

- 使用 Pandas 完成数据清洗和探索性分析
- 使用 Scikit-learn 构建预处理与建模流水线
- 理解训练集、测试集、交叉验证和数据泄漏
- 对比分类模型并进行超参数搜索
- 使用多种分类指标评估模型
- 使用特征重要性和 SHAP 解释模型
- 将训练好的模型保存，并通过 FastAPI 提供预测接口

---

**项目类型：** 机器学习 / 监督学习 / 多分类  
**应用主题：** 睡眠障碍类别预测  
**用途：** 教学实践与机器学习流程演示
