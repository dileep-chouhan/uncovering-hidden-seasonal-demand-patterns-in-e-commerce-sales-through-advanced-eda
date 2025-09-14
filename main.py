import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
dates = pd.date_range(start='2020-01-01', periods=730)
sales = 100 + 50 * np.sin(2 * np.pi * np.arange(730) / 365) + 20 * np.random.randn(730) #Simulate yearly seasonality with noise
sales += 10 * np.sin(2 * np.pi * np.arange(730) / 30) # Simulate monthly seasonality
df = pd.DataFrame({'Date': dates, 'Sales': sales})
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
# --- 2. Data Cleaning and Preparation (In this case, minimal cleaning needed for synthetic data) ---
# Check for missing values (not expected in synthetic data, but good practice)
if df.isnull().values.any():
    print("Warning: Missing values detected. Imputation or removal might be necessary for real-world data.")
# --- 3. Analysis ---
# Calculate monthly average sales
monthly_sales = df.groupby('Month')['Sales'].mean()
#Time series decomposition to separate trend, seasonality, and residuals
decomposition = sm.tsa.seasonal_decompose(df['Sales'], model='additive', period=30) #period set to 30 for monthly seasonality
# --- 4. Visualization ---
#Plot monthly average sales
plt.figure(figsize=(10, 6))
sns.barplot(x=monthly_sales.index, y=monthly_sales.values)
plt.title('Average Monthly Sales')
plt.xlabel('Month')
plt.ylabel('Average Sales')
plt.grid(True)
plt.tight_layout()
plt.savefig('monthly_sales_barplot.png')
print("Plot saved to monthly_sales_barplot.png")
#Plot time series decomposition
plt.figure(figsize=(12, 8))
decomposition.plot()
plt.tight_layout()
plt.savefig('time_series_decomposition.png')
print("Plot saved to time_series_decomposition.png")
#Yearly Sales Trend
yearly_sales = df.groupby('Year')['Sales'].sum()
plt.figure(figsize=(8,6))
plt.plot(yearly_sales.index, yearly_sales.values)
plt.title('Yearly Sales Trend')
plt.xlabel('Year')
plt.ylabel('Total Sales')
plt.savefig('yearly_sales_trend.png')
print("Plot saved to yearly_sales_trend.png")