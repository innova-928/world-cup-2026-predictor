# Predicting 2026 FIFA World Cup Match Outcomes

第一个模型已经实现：**Multinomial Logistic Regression（多分类逻辑回归）**。

输入两支国家队，输出 **90分钟＋伤停补时**结束时的 A胜／平局／B胜概率。当前范围是**世界杯小组赛**，不预测淘汰赛晋级。第二个模型尚未实现。

本项目在2026世界杯之后开发，采用严格的赛前信息回测（retrospective replay），不是当年赛前发布的预测。所有指标来自实际运行，不预设准确率目标。

## 快速运行

建议 Python 3.12，在本目录打开终端。Windows PowerShell：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.download_data
.venv\Scripts\python -m src.train
.venv\Scripts\python -m src.predict --team-a Argentina --team-b France
.venv\Scripts\python -m unittest discover -s tests -v
```

macOS/Linux 将 `.venv\Scripts\python` 替换成 `.venv/bin/python`。下载数据需要网络；训练和预测不需要 GitHub 授权、API key 或付费接口。ZIP交付包已经包含下载的数据和训练好的模型，安装依赖后可以直接运行预测命令；从 GitHub 克隆代码则需先下载数据并训练。

上述 Argentina–France 是**任意两队预测接口的演示**，不是声明它是2026小组赛赛程。模型固定使用2026开赛前的状态，不能作为今天的球队实时实力预测器。

## 文件与产出

| 文件 | 用途 |
|---|---|
| `src/download_data.py` | 下载公开数据，固定Git版本并保存SHA256 |
| `src/features.py` | 清洗、球队名称统一、Elo与最近5场特征 |
| `src/model.py` | 唯一学习模型：逻辑回归；球队A/B交换一致性 |
| `src/train.py` | 训练、2018验证、2022/2026测试、图表和报告 |
| `src/predict.py` | 命令行输入任意两支已有历史数据的球队 |
| `notebooks/model_1_walkthrough.ipynb` | 可按步骤阅读的项目讲解 |
| `tests/test_pipeline.py` | 时间泄漏、概率一致性、数据质量测试 |
| `data/sources.lock.json` | 固定来源提交，重复运行使用同一份数据 |
| `data/download_manifest.json` | 下载时间、原始URL、字节数、校验值 |
| `models/logistic_regression.joblib` | 训练好的模型与2026赛前球队状态 |
| `reports/MODEL_REPORT.md` | 实测指标、实验协议和限制 |
| `reports/worldcup_2026_predictions.csv` | 72场小组赛的三类概率；不含赛果 |
| `reports/worldcup_2026_scored.csv` | 预测与实际赛果的回测对照 |
| `reports/metrics.json` | 完整指标、各类别precision/recall/F1 |
| `reports/data_audit.json` | 每届赛事的数据截止时间和样本数量 |

## 数据来源与标签口径

1. [martj42/international_results](https://github.com/martj42/international_results)：使用1960年至相应世界杯开赛前的成年男子国家队历史比赛计算Elo和近期状态。原始比分可能包含加时，不含点球大战；只用于赛前历史特征，**不直接用作90分钟训练标签**。
2. [openfootball/worldcup.json](https://github.com/openfootball/worldcup.json)：1986—2026世界杯赛程和比分。只选择有 `group` 字段的小组赛，用 `score.ft` 或旧版数组比分作为90分钟标签。1986年以来世界杯小组赛无加时；淘汰赛行明确排除。

两个来源均声明CC0，原始许可随下载保存。数据由社区维护，不能声称是FIFA认证数据。下载后保留原始文件，不直接修改它们；对冲突重复比分的所有行一并排除，并在审计文件记录数量。当前版本的冲突是1974-02-17 Tahiti–New Caledonia的两条相反赛果。

国家名称按数据源的继承关系统一，例如West Germany→Germany、Soviet Union→Russia、Yugoslavia→Serbia。它是一项历史数据对齐假设，不代表这些球队在历史上是同一政治实体。

## 特征如何构建

每届世界杯开赛日为排他的信息截止日期，**当天和此后的比赛全部不可用于特征**。整届赛事使用同一份赛前球队状态，后续小组赛不偷看前一轮结果。

| 特征 | 含义 |
|---|---|
| `elo_diff` | 双方赛前Elo差 |
| `form_diff` | 最近5场平均积分差，胜3平1负0 |
| `goals_for_diff` | 最近5场场均进球差 |
| `goals_against_diff` | 最近5场场均失球差 |
| `rest_days_diff` | 截止日距上一场比赛天数差，各队上限90天 |
| `experience_diff` | log(1＋历史比赛场数)之差 |
| `host_team_diff` | A是否东道主−B是否东道主；2026三支东道主均计入 |

历史记录同时包括球队作为主队和客队的比赛。Elo初始1500，友谊赛K=20、其他比赛K=40；非中立场给名义主队100分调整。同日Elo先计算再统一更新。这些参数在看测试结果前固定。

`host_team_diff`是赛事东道主身份，不是精确的比赛场地主场优势。后续可增加场地、旅行距离和阵容因素，但本版不包含这些特征。

## 实验流程

1. **1986—2014：训练**，在训练折内拟合StandardScaler和Logistic Regression。
2. **2018：验证**，在C={0.01, 0.1, 1, 10}中选择Log Loss最低的参数。
3. **2022：历史测试**，固定参数，用1986—2018重训后评估48场小组赛。
4. **2026：最终回测**，固定参数，用1986—2022重训，赛前历史截止2026-06-11，生成72场小组赛预测后再评分。

不随机拆分比赛，不在全量数据上拟合标准化器，不根据2022或2026指标再选参数。A/B交换的数据增强仅发生在训练折内；预测时对两个方向的概率取平均，确保交换球队后胜负概率互换、平局概率保持不变。

为了判断模型是否有用，报告训练集类别频率的固定概率参考。它没有训练第二种机器学习模型。主要指标是Log Loss，另报告Accuracy、Macro-F1、各类别召回率和混淆矩阵。校准曲线仅用于描述，没有用测试数据做校准。

## 如何解释结果

概率不是承诺；概率最高的赛果也可能不到50%。对平局的召回率尤其需要关注。世界杯测试场次少，不应根据单次准确率断言模型稳定可靠。此模型也不直接给出冠军概率。

读取joblib仅限本项目生成或你信任的模型文件。当前项目不包含任何账号凭据、用户密码或GitHub token。

## GitHub上传

推荐仓库名：`world-cup-2026-predictor`。默认建议使用私有仓库。源码、测试、来源锁文件和报告可提交；原始数据和模型已被`.gitignore`排除，克隆后用上述命令重建。上传前先创建空仓库，并把它授权给GitHub连接。
