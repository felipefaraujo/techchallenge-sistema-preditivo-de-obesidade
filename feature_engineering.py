# ============================================================
# FASE 2 — Feature Engineering + Preparação para o Modelo
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import warnings
warnings.filterwarnings('ignore')

# --- 1. Carregar os dados ---
df = pd.read_csv('Obesity.csv')
print("Dataset carregado:", df.shape)

# --- 2. Arredondar colunas com "ruído decimal" ---
# Conforme o dicionário, FCVC, NCP, CH2O, FAF e TUE são escalas inteiras
# mas vieram com decimais no CSV. Vamos arredondar.
for col in ['FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']:
    df[col] = df[col].round().astype(int)

print("\nApós arredondamento:")
print(df[['FCVC','NCP','CH2O','FAF','TUE']].describe())

# --- 3. Criar feature de IMC (feature nova!) ---
# IMC = Peso / (Altura²) — muito relevante para prever obesidade
df['BMI'] = df['Weight'] / (df['Height'] ** 2)
df['BMI'] = df['BMI'].round(2)
print("\nIMC calculado (primeiros valores):", df['BMI'].head().tolist())

# --- 4. Codificar variáveis categóricas ---
# O modelo de ML só entende números, então precisamos converter texto em número.

# 4a. Variáveis binárias (yes/no) → 1/0
binarias = ['family_history', 'FAVC', 'SMOKE', 'SCC']
for col in binarias:
    df[col] = df[col].map({'yes': 1, 'no': 0})

# 4b. Gênero → 1/0
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

# 4c. Variáveis ordinais (têm ordem lógica)
# CAEC e CALC: no=0, Sometimes=1, Frequently=2, Always=3
ordem_freq = {'no': 0, 'Sometimes': 1, 'Frequently': 2, 'Always': 3}
df['CAEC'] = df['CAEC'].map(ordem_freq)
df['CALC'] = df['CALC'].map(ordem_freq)

# 4d. MTRANS: sem ordem clara → usamos Label Encoding
le_mtrans = LabelEncoder()
df['MTRANS'] = le_mtrans.fit_transform(df['MTRANS'])

# 4e. Variável alvo (Obesity) → Label Encoding
le_target = LabelEncoder()
df['Obesity_encoded'] = le_target.fit_transform(df['Obesity'])

print("\nClasses de Obesidade codificadas:")
for i, classe in enumerate(le_target.classes_):
    print(f"  {i} → {classe}")

# --- 5. Separar Features (X) e Target (y) ---
features = ['Gender','Age','Height','Weight','family_history','FAVC',
            'FCVC','NCP','CAEC','SMOKE','CH2O','SCC','FAF','TUE',
            'CALC','MTRANS','BMI']

X = df[features]
y = df['Obesity_encoded']

print(f"\nFeatures usadas: {features}")
print(f"Shape de X: {X.shape}")
print(f"Shape de y: {y.shape}")

# --- 6. Dividir em treino e teste ---
# 80% para treinar o modelo, 20% para testar se ele aprendeu bem
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTreino: {X_train.shape[0]} linhas | Teste: {X_test.shape[0]} linhas")

# --- 7. Normalizar as colunas numéricas contínuas ---
# Isso faz com que Age, Height, Weight e BMI fiquem na mesma escala,
# evitando que o modelo dê mais peso a quem tem valores maiores.
scaler = StandardScaler()
cols_escala = ['Age', 'Height', 'Weight', 'BMI']

X_train[cols_escala] = scaler.fit_transform(X_train[cols_escala])
X_test[cols_escala]  = scaler.transform(X_test[cols_escala])

print("\nNormalização aplicada nas colunas:", cols_escala)

# --- 8. Salvar os artefatos para usar no modelo e no Streamlit ---
joblib.dump(X_train, 'X_train.pkl')
joblib.dump(X_test,  'X_test.pkl')
joblib.dump(y_train, 'y_train.pkl')
joblib.dump(y_test,  'y_test.pkl')
joblib.dump(scaler,  'scaler.pkl')
joblib.dump(le_target, 'label_encoder_target.pkl')
joblib.dump(le_mtrans, 'label_encoder_mtrans.pkl')
joblib.dump(features,  'features_list.pkl')

print("\n✅ Todos os artefatos salvos com sucesso!")
print("Arquivos gerados: X_train.pkl, X_test.pkl, y_train.pkl,")
print("                  y_test.pkl, scaler.pkl, label_encoder_target.pkl,")
print("                  label_encoder_mtrans.pkl, features_list.pkl")