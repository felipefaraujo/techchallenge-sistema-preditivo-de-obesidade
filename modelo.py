# ============================================================
# FASE 3 — Treinamento e Avaliação do Modelo
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# --- 1. Carregar os artefatos gerados na Fase 2 ---
print("Carregando dados processados...")
X_train = joblib.load('X_train.pkl')
X_test  = joblib.load('X_test.pkl')
y_train = joblib.load('y_train.pkl')
y_test  = joblib.load('y_test.pkl')
le_target = joblib.load('label_encoder_target.pkl')
features  = joblib.load('features_list.pkl')

print(f"Treino: {X_train.shape} | Teste: {X_test.shape}")

# --- 2. Treinar o modelo Random Forest ---
# Random Forest é como uma "votação" de várias árvores de decisão.
# Cada árvore aprende um pouco diferente, e no final elas votam
# juntas para dar a resposta. É muito robusto e preciso!
print("\nTreinando Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=200,    # 200 árvores votando juntas
    max_depth=None,      # sem limite de profundidade
    random_state=42,     # garante que o resultado seja reproduzível
    n_jobs=-1            # usa todos os núcleos do processador
)
rf_model.fit(X_train, y_train)

# --- 3. Avaliar o Random Forest ---
y_pred_rf = rf_model.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)
print(f"\n✅ Acurácia do Random Forest: {acc_rf:.4f} ({acc_rf*100:.2f}%)")

# --- 4. Treinar também um Gradient Boosting para comparar ---
# Gradient Boosting aprende de forma sequencial — cada árvore nova
# foca em corrigir os erros da árvore anterior. Costuma ser muito preciso!
print("\nTreinando Gradient Boosting...")
gb_model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)
gb_model.fit(X_train, y_train)

y_pred_gb = gb_model.predict(X_test)
acc_gb = accuracy_score(y_test, y_pred_gb)
print(f"✅ Acurácia do Gradient Boosting: {acc_gb:.4f} ({acc_gb*100:.2f}%)")

# --- 5. Escolher o melhor modelo ---
if acc_rf >= acc_gb:
    best_model = rf_model
    best_preds = y_pred_rf
    best_name  = "Random Forest"
    best_acc   = acc_rf
else:
    best_model = gb_model
    best_preds = y_pred_gb
    best_name  = "Gradient Boosting"
    best_acc   = acc_gb

print(f"\n🏆 Melhor modelo: {best_name} com {best_acc*100:.2f}% de acurácia")

# --- 6. Relatório detalhado do melhor modelo ---
print("\n" + "=" * 60)
print(f"RELATÓRIO COMPLETO — {best_name}")
print("=" * 60)
print(classification_report(
    y_test, best_preds,
    target_names=le_target.classes_
))

# --- 7. Matriz de Confusão ---
# A matriz de confusão mostra onde o modelo acertou e onde errou.
# Cada linha é o valor real, cada coluna é o que o modelo previu.
fig, ax = plt.subplots(figsize=(10, 8))
cm = confusion_matrix(y_test, best_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=le_target.classes_)
disp.plot(ax=ax, xticks_rotation=45, colorbar=True)
ax.set_title(f'Matriz de Confusão — {best_name}\nAcurácia: {best_acc*100:.2f}%',
             fontsize=14, pad=15)
plt.tight_layout()
plt.savefig('matriz_confusao.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n📊 Matriz de confusão salva em: matriz_confusao.png")

# --- 8. Importância das Features ---
# Isso mostra quais características mais influenciaram nas previsões.
importances = best_model.feature_importances_
indices = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(range(len(features)),
              importances[indices],
              color=plt.cm.viridis(np.linspace(0.2, 0.9, len(features))))
ax.set_xticks(range(len(features)))
ax.set_xticklabels([features[i] for i in indices], rotation=45, ha='right')
ax.set_title(f'Importância das Features — {best_name}', fontsize=14)
ax.set_ylabel('Importância')
ax.set_xlabel('Feature')
plt.tight_layout()
plt.savefig('importancia_features.png', dpi=150, bbox_inches='tight')
plt.close()
print("📊 Importância das features salva em: importancia_features.png")

print("\nTop 5 features mais importantes:")
for i in range(5):
    print(f"  {i+1}. {features[indices[i]]}: {importances[indices[i]]:.4f}")

# --- 9. Salvar o modelo final ---
joblib.dump(best_model, 'modelo_final.pkl')
joblib.dump(best_name,  'modelo_nome.pkl')
print(f"\n✅ Modelo '{best_name}' salvo em: modelo_final.pkl")
print("\n🎉 FASE 3 CONCLUÍDA! Modelo pronto para deploy.")