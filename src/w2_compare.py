from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
import numpy as np
import matplotlib.pyplot as plt

# 1. 加权逻辑回归
model_bal = LogisticRegression(max_iter=1000, class_weight="balanced")
model_bal.fit(X_train, y_train)
score_bal = model_bal.predict_proba(X_test)[:, 1]
print("LR balanced AUC:", roc_auc_score(y_test, score_bal))
order_b = np.argsort(-score_bal)
y_sorted_b = np.array(y_test)[order_b]
bad_b = np.cumsum(y_sorted_b == 1) / (y_sorted_b == 1).sum()
good_b = np.cumsum(y_sorted_b == 0) / (y_sorted_b == 0).sum()
print("LR balanced KS:", np.max(bad_b - good_b))

# 2. 随机森林
model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
model_rf.fit(X_train, y_train)
score_rf = model_rf.predict_proba(X_test)[:, 1]
print("RF AUC:", roc_auc_score(y_test, score_rf))
order_r = np.argsort(-score_rf)
y_sorted_r = np.array(y_test)[order_r]
bad_r = np.cumsum(y_sorted_r == 1) / (y_sorted_r == 1).sum()
good_r = np.cumsum(y_sorted_r == 0) / (y_sorted_r == 0).sum()
print("RF KS:", np.max(bad_r - good_r))

# 3. 三张图
fpr_b, tpr_b, _ = roc_curve(y_test, score_bal)
fpr_r, tpr_r, _ = roc_curve(y_test, score_rf)
plt.figure()
plt.plot(fpr, tpr, label=f"LR (AUC = {auc:.3f})")
plt.plot(fpr_b, tpr_b, label="LR balanced")
plt.plot(fpr_r, tpr_r, label="Random forest")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.legend()
plt.savefig("/content/roc_compare.png", dpi=120)
plt.show()

plt.figure()
plt.plot(bad, label="Bad (default)")
plt.plot(good, label="Good (normal)")
plt.xlabel("Sorted by score, high to low")
plt.ylabel("Cumulative share")
plt.legend()
plt.savefig("/content/ks_curve.png", dpi=120)
plt.show()

plt.figure()
plt.bar(["X1", "X6", "X12"], model_rf.feature_importances_)
plt.ylabel("Importance")
plt.savefig("/content/feature_importance.png", dpi=120)
plt.show()