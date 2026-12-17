"""Bai tap buoi 8: phan loai hoa Iris bang k-NN va MLP, so sanh accuracy tren tap kiem tra."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("data/iris.csv")
X, y = df.iloc[:, :4].to_numpy(), df["nhan"].to_numpy()
names = ["setosa", "versicolor", "virginica"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# k-NN viet tu dau (NumPy) - khong chuan hoa, giong slide 28
def knn_predict(x, k=5):
    d = np.sqrt(((X_tr - x) ** 2).sum(axis=1))
    return np.bincount(y_tr[np.argsort(d)[:k]]).argmax()
pred_knn = np.array([knn_predict(x) for x in X_te])

# MLP (16, 8) co chuan hoa, giong slide 62
sc = StandardScaler().fit(X_tr)
mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)
mlp.fit(sc.transform(X_tr), y_tr)
pred_mlp = mlp.predict(sc.transform(X_te))

for name, p in [("k-NN (k=5)", pred_knn), ("MLP (16,8)", pred_mlp)]:
    print(f"== {name}: accuracy = {accuracy_score(y_te, p):.3f}  ({(p == y_te).sum()}/{len(y_te)})")
    print(confusion_matrix(y_te, p))
    print(classification_report(y_te, p, target_names=names, digits=3))

# Kiem tra chat hon: k-NN cua sklearn tren du lieu chuan hoa + cross-validation 5 phan
knn = KNeighborsClassifier(5)
print("k-NN sklearn (chua chuan hoa) test:", round(knn.fit(X_tr, y_tr).score(X_te, y_te), 3))
Xs = sc.transform(X)
for name, m in [("k-NN", knn), ("MLP", mlp)]:
    s = cross_val_score(m, Xs, y, cv=5)
    print(f"CV 5-fold {name}: {s.mean():.3f} +/- {s.std():.3f}")
