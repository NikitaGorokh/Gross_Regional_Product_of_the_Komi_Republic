import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

df = pd.read_csv('OilData.csv', sep=';')
df.columns = df.columns.str.strip()

df['Real_GRP'] = df['GRP'] / (df['GDP deflator'] / 100)

def run_analysis(grp_col_name):
    
    df_slice = df[(df['Year'] >= 2010) & (df['Year'] <= 2024)]
    
    corr_oil = df_slice[grp_col_name].corr(df_slice['Oil Price'])
    corr_usd = df_slice[grp_col_name].corr(df_slice['USD RUB'])
    
    print(f"Correlation between GRP and Oil Prices:   {corr_oil:.4f}")
    print(f"Correlation between GRP and the USD/RUB exchange rate: {corr_usd:.4f}")
    
    X1 = df_slice[['Oil Price', 'USD RUB']].values
    y1 = df_slice[grp_col_name].values
    
    model1 = LinearRegression()
    model1.fit(X1, y1)
    r2_1 = r2_score(y1, model1.predict(X1))
    
    print(f"\nModel 1: synchronous")
    print(f"R²: {r2_1:.4f}")
    print(f"Intercept:                          {model1.intercept_:.2f}")
    print(f"coef. oil:                          {model1.coef_[0]:.4f}")
    print(f"coef. USD/RUB exchange rate:        {model1.coef_[1]:.4f}")
    
    y_lag = df[df['Year'].between(2010, 2024)][grp_col_name].values
    
    x_lag_data = df[df['Year'].between(2009, 2023)][['Oil Price', 'USD RUB']].values
    
    model2 = LinearRegression()
    model2.fit(x_lag_data, y_lag)
    r2_2 = r2_score(y_lag, model2.predict(x_lag_data))
    
    print(f"\nModel 2: lagging")
    print(f"R²: {r2_2:.4f}")
    print(f"Intercept:                          {model2.intercept_:.2f}")
    print(f"coef. oil:                          {model2.coef_[0]:.4f}")
    print(f"coef. USD/RUB exchange rate:        {model2.coef_[1]:.4f}")
    
    return r2_1, r2_2

print('         Normal GRP:\n')

r2_nom_1, r2_nom_2 = run_analysis('GRP')

print('\n\n     Real GRP:\n')

r2_real_1, r2_real_2 = run_analysis('Real_GRP')

print("\n\nfinal comparison R²")
print(f"Normal GRP: synchronous={r2_nom_1:.4f}, lagging={r2_nom_2:.4f}")
print(f"Real GRP:   synchronous={r2_real_1:.4f}, lagging={r2_real_2:.4f}")