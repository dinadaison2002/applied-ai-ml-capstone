from sklearn.tree import DecisionTreeClassifier

def run_task(X_train, X_test, y_train, y_test):
    print("\n--- Task 2: Controlled Decision Tree ---")
    dt = DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42)
    dt.fit(X_train, y_train)
    print(f"Train Accuracy: {dt.score(X_train, y_train):.4f}")
    print(f"Test Accuracy: {dt.score(X_test, y_test):.4f}")
    return dt
