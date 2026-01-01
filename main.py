import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os

filename = "Salary_Data.csv"

if not os.path.exists(filename):
    print(f"Error: File '{filename}' tidak ditemukan di folder ini!")
    exit()

df = pd.read_csv(filename)

print("Data berhasil dibaca!")
print(df.head())
print(f"\nJumlah baris: {len(df)}")

# Data Understanding
print("\n" + "="*50)
print("INFO DATA")
print("="*50)
print(df.info())

print("\n" + "="*50)
print("STATISTIK DESKRIPTIF")
print("="*50)
print(df.describe())

print("\n" + "="*50)
print("KORELASI")
print("="*50)
print(df.corr())

# Visualisasi 1: Distribusi
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
sns.histplot(df['YearsExperience'], kde=True, color='skyblue', bins=15)
plt.title('Distribusi Years of Experience')
plt.xlabel('YearsExperience')

plt.subplot(1, 2, 2)
sns.histplot(df['Salary'], kde=True, color='salmon', bins=15)
plt.title('Distribusi Salary')
plt.xlabel('Salary')

plt.tight_layout()
plt.show()

# Visualisasi 2: Scatter Plot
plt.figure(figsize=(10, 6))
sns.scatterplot(x='YearsExperience', y='Salary', data=df, s=100, color='purple')
plt.title('Hubungan YearsExperience vs Salary')
plt.xlabel('Years of Experience')
plt.ylabel('Salary')
plt.grid(True)
plt.show()

# Data Preparation
X = df[['YearsExperience']]
y = df['Salary']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modeling - Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

print("\n" + "="*50)
print("HASIL MODEL LINEAR REGRESSION")
print("="*50)
print(f"Intercept      : {model.intercept_:,.2f}")
print(f"Slope (koefisien): {model.coef_[0]:,.2f}")
print(f"Artinya: Setiap tambah 1 tahun pengalaman, gaji naik rata-rata {model.coef_[0]:,.0f}")

# Prediksi
y_pred = model.predict(X_test)

# Evaluasi
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

print(f"\nR-squared      : {r2:.4f} ({r2*100:.2f}%)")
print(f"Mean Squared Error : {mse:,.0f}")
print(f"RMSE           : {rmse:,.0f}")

# Visualisasi Hasil Regresi
plt.figure(figsize=(12, 8))

# Plot data asli
plt.scatter(X, y, color='blue', label='Data Asli', s=80, alpha=0.8)

# Plot garis regresi (untuk semua data)
X_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
y_line = model.predict(X_line)
plt.plot(X_line, y_line, color='red', linewidth=3, label='Garis Regresi')

plt.title('Linear Regression: Prediksi Gaji Berdasarkan Pengalaman Kerja', fontsize=16)
plt.xlabel('Years of Experience', fontsize=12)
plt.ylabel('Salary', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

# Tambahkan anotasi koefisien
plt.text(1, 120000, f'y = {model.coef_[0]:,.0f}x + {model.intercept_:,.0f}\nR² = {r2:.3f}', 
         fontsize=12, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

plt.tight_layout()
plt.show()

# Contoh Prediksi Baru
print("\n" + "="*50)
print("CONTOH PREDIKSI")
print("="*50)
pengalaman = float(input("Masukkan tahun pengalaman kerja (contoh: 8.5): "))
prediksi = model.predict([[pengalaman]])[0]
print(f"Prediksi gaji untuk {pengalaman} tahun pengalaman: {prediksi:,.2f}")