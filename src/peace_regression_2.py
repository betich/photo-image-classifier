import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

# ----- Prepare data in log10 space -----
X = []
y = []

for d in data:
    log_t = np.log10(d["t"])
    X.append([d["f"], log_t])
    y.append(1 if d["label"] == "high f landscape" else 0)

X = np.array(X)
y = np.array(y)

# Separate arrays for plotting
high_f_f_arr = np.array([d["f"] for d in data if d["label"] == "high f landscape"])
high_f_logt = np.log10([d["t"] for d in data if d["label"] == "high f landscape"])
low_f_f_arr = np.array([d["f"] for d in data if d["label"] == "low f potrait"])
low_f_logt = np.log10([d["t"] for d in data if d["label"] == "low f potrait"])

# ----- Fit classifier -----
clf = LogisticRegression().fit(X, y)

w1, w2 = clf.coef_[0]
b = clf.intercept_[0]

# ----- Build decision boundary in (f, log10(t)) space -----
xmin = X[:, 0].min() - 1
xmax = X[:, 0].max() + 1
xx = np.linspace(xmin, xmax, 200)

# line: w1 * f + w2 * logt + b = 0  ->  logt = -(w1 * f + b) / w2
logt_line = -(w1 * xx + b) / w2

# ----- Plot -----
plt.figure(figsize=(8, 6))

plt.scatter(high_f_f_arr, high_f_logt, label="high f landscape")
plt.scatter(low_f_f_arr, low_f_logt, label="low f portrait")

plt.plot(xx, logt_line, "k--", label="Decision Boundary (Classifier)")

plt.xlabel("F-number (f-stop)")
plt.ylabel("log10 Shutter speed (seconds)")
plt.title("Classification Boundary: Landscape vs Portrait")
plt.grid(True, ls="--", alpha=0.4)

# keep y-limits around your data so things don’t blow up
all_logt = np.concatenate([high_f_logt, low_f_logt])
plt.ylim(all_logt.min() - 0.5, all_logt.max() + 0.5)

plt.legend()
plt.tight_layout()
plt.show()
