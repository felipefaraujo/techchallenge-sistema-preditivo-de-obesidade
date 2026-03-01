# ============================================================
# FASE 2 — Exploração dos Dados (EDA)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# --- 1. Carregar os dados ---
df = pd.read_csv('Obesity.csv')

print("=" * 60)
print("SHAPE DO DATASET (linhas x colunas):")
print(df.shape)

print("\n" + "=" * 60)
print("PRIMEIRAS 5 LINHAS:")
print(df.head())

print("\n" + "=" * 60)
print("TIPOS DE DADOS E VALORES NULOS:")
print(df.info())

print("\n" + "=" * 60)
print("ESTATÍSTICAS DESCRITIVAS (colunas numéricas):")
print(df.describe())

print("\n" + "=" * 60)
print("VALORES NULOS POR COLUNA:")
print(df.isnull().sum())

print("\n" + "=" * 60)
print("DISTRIBUIÇÃO DA VARIÁVEL ALVO (Obesity):")
print(df['Obesity'].value_counts())

print("\n" + "=" * 60)
print("VALORES ÚNICOS POR COLUNA CATEGÓRICA:")
categoricas = ['Gender','family_history','FAVC','CAEC','SMOKE','SCC','CALC','MTRANS','Obesity']
for col in categoricas:
    print(f"  {col}: {df[col].unique()}")