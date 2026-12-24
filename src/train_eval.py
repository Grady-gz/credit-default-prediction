from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
import numpy as np
import matplotlib.pyplot as plt

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
score = model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, score)
fpr, tpr, _ = roc_curve(y_test, score)
order = np.argsort(-score)
y_sorted = np.array(y_test)[order]
bad = np.cumsum(y_sorted == 1) / (y_sorted == 1).sum()
good = np.cumsum(y_sorted == 0) / (y_sorted == 0).sum()
ks = np.max(bad - good)
print(auc, ks)

plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.legend()
plt.savefig("/content/roc.png", dpi=120)
plt.show()