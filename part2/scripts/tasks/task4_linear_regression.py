import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score

def run_task(X_cols, X_train_scaled, X_test_scaled, y_train, y_test):
    print("\n--- Task 4: Linear & Ridge Regressions ---")
    
    # OLS Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    
    mse_lr = mean_squared_error(y_test, y_pred_lr)
    r2_lr = r2_score(y_test, y_pred_lr)
    print("Linear Regression Results:")
    print(f"  MSE: {mse_lr:.4f} | R²: {r2_lr:.4f}")
    
    # Ridge Regression
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)
    y_pred_ridge = ridge.predict(X_test_scaled)
    
    mse_ridge = mean_squared_error(y_test, y_pred_ridge)
    r2_ridge = r2_score(y_test, y_pred_ridge)
    print("\nRidge Regression Results (alpha=1.0):")
    print(f"  MSE: {mse_ridge:.4f} | R²: {r2_ridge:.4f}")
    
    # Top coefficients
    coef_df = pd.DataFrame({'Feature': X_cols, 'Coef': lr.coef_})
    coef_df['Abs_Coef'] = coef_df['Coef'].abs()
    print("\nTop 3 Linear Regression Coefficients:")
    print(coef_df.sort_values(by='Abs_Coef', ascending=False).head(3))
