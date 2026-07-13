from sklearn.tree import DecisionTreeClassifier

def run_task(X_train, X_test, y_train, y_test):
    print("\n--- Task 3: Gini vs Entropy Comparison ---")
    dt_g = DecisionTreeClassifier(max_depth=5, criterion='gini', random_state=42)
    dt_g.fit(X_train, y_train)
    print(f"Gini DT Test Accuracy: {dt_g.score(X_test, y_test):.4f}")
    
    dt_e = DecisionTreeClassifier(max_depth=5, criterion='entropy', random_state=42)
    dt_e.fit(X_train, y_train)
    print(f"Entropy DT Test Accuracy: {dt_e.score(X_test, y_test):.4f}")
