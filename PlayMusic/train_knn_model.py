import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib

# ===============================
# LOAD DATASET
# ===============================

data = np.loadtxt("dataset.csv", delimiter=",")

X = data[:, :-1]   # fitur
y = data[:, -1].astype(int)  # label harus integer

# ===============================
# TRAIN MODEL
# ===============================

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X, y)

# ===============================
# SAVE MODEL
# ===============================

joblib.dump(model, "gesture_knn_model.pkl")

print("Training selesai! Model tersimpan sebagai gesture_knn_model.pkl")
