from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def run_task(X, y_reg, y_clf):
    print("\n--- Task 3: Train-Test Split & Scaling ---")
    
    X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    _, _, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42)
    
    scaler_reg = StandardScaler()
    X_train_reg_scaled = scaler_reg.fit_transform(X_train)
    X_test_reg_scaled = scaler_reg.transform(X_test)
    
    scaler_clf = StandardScaler()
    X_train_clf_scaled = scaler_clf.fit_transform(X_train)
    X_test_clf_scaled = scaler_clf.transform(X_test)
    
    return (X_train, X_test, 
            X_train_reg_scaled, X_test_reg_scaled, y_train_reg, y_test_reg,
            X_train_clf_scaled, X_test_clf_scaled, y_train_clf, y_test_clf)
