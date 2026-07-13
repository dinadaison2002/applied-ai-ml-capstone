from sklearn.tree import DecisionTreeClassifier

def run_task(X_train, X_test, y_train, y_test):
    print("\n--- Task 1: Unconstrained Decision Tree Baseline ---")
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    print(f"Train Accuracy: {dt.score(X_train, y_train):.4f}")
    print(f"Test Accuracy: {dt.score(X_test, y_test):.4f}")
