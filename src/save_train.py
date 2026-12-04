import pandas as pd
from sklearn.model_selection import train_test_split
from config import SEED

data = pd.read_csv("data/UCI_Credit_Card.csv").drop(columns=["ID"])
data["EDUCATION"] = data["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
data["MARRIAGE"] = data["MARRIAGE"].replace({0: 3})
X = data.drop(columns=["default.payment.next.month"])
y = data["default.payment.next.month"]
X_train, _, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
X_train.to_csv("artifacts/X_train.csv", index=False)
print(X_train.shape)  # expect (24000, 23)