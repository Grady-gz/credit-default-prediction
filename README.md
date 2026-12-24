用信用额度、历史还款状态、账单金额等少数几个特征，预测下月是否违约；用AUC和KS评估；目标是把流程跑通并讲清楚，不追求精度。

## 数据
UCI Machine Learning Repository：Default of Credit Card Clients（30,000 行 × 25 列，违约率 22.12%）。
使用 3 个特征：X1 信用额度、X6 还款状态、X12 账单金额。
License: CC BY 4.0. 引用：Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

## 方法
清洗（去 ID、无缺失）→ 分层划分 7:3（random_state=42, stratify=y）→ 逻辑回归基线
→ class_weight="balanced" → 随机森林对照 → AUC / KS 与 ROC、KS 曲线、特征重要性。
脚本按序运行：src/load_clean.py → features.py → train_eval.py → w2_compare.py

## 结果

| 模型 | AUC | KS |
|---|---|---|
| 逻辑回归（基线） | 0.704 | 0.359 |
| 逻辑回归 + class_weight | 0.703 | 0.359 |
| 随机森林 | 0.683 | 0.278 |

![ROC 对比](output/roc_compare.png)
![KS 曲线](output/ks_curve.png)
![特征重要性](output/feature_importance.png)

AUC 0.704 / KS 0.359；前 28% 的客户覆盖 56% 的违约者，代价是误伤 20% 正常客户。
仅 3 个特征下线性基线优于树模型，详见 output/业务结论.md。

## 局限
仅 3 个特征；单一时间窗口，换客群或换期可能失效；未做跨期验证；
AUC 0.704 只算"能用"；定位是人工复核的排序初筛，不做自动拒贷。

## 不做
- 不做投资建议、不给任何理财/择时结论
- 不追精度：不上复杂模型、不调参
- 不做产品化：不写 API、不做前端
- 中途不换数据集