from sklearn.model_selection import train_test_split
X = df[["X1", "X6", "X12"]]
y = df["Y"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
print(y_train.mean(), y_test.mean())