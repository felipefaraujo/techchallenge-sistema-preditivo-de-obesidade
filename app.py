# ============================================================
# FASE 4 — Aplicação Streamlit: Sistema Preditivo + Dashboard
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import joblib
import warnings
warnings.filterwarnings('ignore')

# ── Configuração da página ──────────────────────────────────
st.set_page_config(
    page_title="ObesityAI — Sistema Preditivo",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Carregar artefatos ──────────────────────────────────────
@st.cache_resource
def carregar_artefatos():
    modelo      = joblib.load('modelo_final.pkl')
    scaler      = joblib.load('scaler.pkl')
    le_target   = joblib.load('label_encoder_target.pkl')
    le_mtrans   = joblib.load('label_encoder_mtrans.pkl')
    features    = joblib.load('features_list.pkl')
    return modelo, scaler, le_target, le_mtrans, features

modelo, scaler, le_target, le_mtrans, features = carregar_artefatos()

@st.cache_data
def carregar_dados():
    df = pd.read_csv('Obesity.csv')
    for col in ['FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']:
        df[col] = df[col].round().astype(int)
    df['BMI'] = (df['Weight'] / (df['Height'] ** 2)).round(2)
    return df

df = carregar_dados()

# ── Mapeamentos para exibição ───────────────────────────────
OBESITY_LABELS = {
    'Insufficient_Weight': ('Abaixo do Peso',    '🔵', '#3498db'),
    'Normal_Weight':       ('Peso Normal',        '🟢', '#2ecc71'),
    'Overweight_Level_I':  ('Sobrepeso Grau I',   '🟡', '#f1c40f'),
    'Overweight_Level_II': ('Sobrepeso Grau II',  '🟠', '#e67e22'),
    'Obesity_Type_I':      ('Obesidade Grau I',   '🔴', '#e74c3c'),
    'Obesity_Type_II':     ('Obesidade Grau II',  '🔴', '#c0392b'),
    'Obesity_Type_III':    ('Obesidade Grau III', '🚨', '#922b21'),
}

RECOMENDACOES = {
    'Insufficient_Weight': "⚠️ Paciente abaixo do peso ideal. Recomenda-se avaliação nutricional para ganho de massa de forma saudável.",
    'Normal_Weight':       "✅ Paciente com peso dentro da faixa saudável. Manter hábitos atuais com acompanhamento periódico.",
    'Overweight_Level_I':  "⚠️ Sobrepeso detectado. Recomenda-se orientação nutricional e aumento da atividade física.",
    'Overweight_Level_II': "⚠️ Sobrepeso acentuado. Avaliação médica e nutricional urgente. Risco aumentado de comorbidades.",
    'Obesity_Type_I':      "🔴 Obesidade Grau I. Encaminhar para endocrinologista e nutricionista. Investigar síndrome metabólica.",
    'Obesity_Type_II':     "🔴 Obesidade Grau II. Alto risco cardiovascular. Acompanhamento multidisciplinar necessário.",
    'Obesity_Type_III':    "🚨 Obesidade Grau III (Mórbida). Risco de vida elevado. Avaliação para intervenção cirúrgica indicada.",
}

# ── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/hospital.png", width=80)
    st.title("ObesityAI")
    st.caption("Sistema de Apoio ao Diagnóstico de Obesidade")
    st.divider()
    pagina = st.radio(
        "Navegação",
        ["🩺 Sistema Preditivo", "📊 Dashboard Analítico"],
        label_visibility="collapsed"
    )
    st.divider()
    st.caption("Tech Challenge Fase 4 — POSTECH")
    st.caption("Data Analytics · Grupo 53")

# ══════════════════════════════════════════════════════════════
# PÁGINA 1 — SISTEMA PREDITIVO
# ══════════════════════════════════════════════════════════════
if pagina == "🩺 Sistema Preditivo":

    st.title("🩺 Sistema Preditivo de Obesidade")
    st.markdown("Preencha os dados do paciente abaixo para obter o diagnóstico preditivo.")
    st.divider()

    with st.form("formulario_paciente"):
        st.subheader("👤 Dados do Paciente")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender  = st.selectbox("Gênero", ["Masculino", "Feminino"])
            age     = st.number_input("Idade (anos)", 14, 80, 25)
            height  = st.number_input("Altura (m)", 1.40, 2.10, 1.70, step=0.01, format="%.2f")
            weight  = st.number_input("Peso (kg)", 30.0, 200.0, 70.0, step=0.5)
            family  = st.selectbox("Histórico familiar de excesso de peso?", ["Sim", "Não"])

        with col2:
            favc    = st.selectbox("Consome alimentos calóricos com frequência?", ["Sim", "Não"])
            fcvc    = st.selectbox("Frequência de consumo de vegetais",
                                   ["Raramente (1)", "Às vezes (2)", "Sempre (3)"])
            ncp     = st.selectbox("Número de refeições principais por dia",
                                   ["1 refeição", "2 refeições", "3 refeições", "4 ou mais"])
            caec    = st.selectbox("Come entre as refeições?",
                                   ["Não", "Às vezes", "Frequentemente", "Sempre"])
            smoke   = st.selectbox("Fumante?", ["Não", "Sim"])

        with col3:
            ch2o    = st.selectbox("Consumo diário de água",
                                   ["Menos de 1L", "Entre 1L e 2L", "Mais de 2L"])
            scc     = st.selectbox("Monitora calorias ingeridas?", ["Não", "Sim"])
            faf     = st.selectbox("Frequência de atividade física",
                                   ["Nenhuma (0)", "1-2x por semana (1)",
                                    "3-4x por semana (2)", "5x ou mais (3)"])
            tue     = st.selectbox("Tempo com dispositivos eletrônicos/dia",
                                   ["0-2 horas (0)", "3-5 horas (1)", "Mais de 5 horas (2)"])
            calc    = st.selectbox("Consumo de álcool",
                                   ["Não bebo", "Às vezes", "Frequentemente", "Sempre"])
            mtrans  = st.selectbox("Meio de transporte habitual",
                                   ["Carro", "Moto", "Bicicleta",
                                    "Transporte Público", "A pé"])

        submitted = st.form_submit_button("🔍 Realizar Diagnóstico", use_container_width=True)

    # ── Processar previsão ────────────────────────────────────
    if submitted:
        # Converter inputs para valores numéricos
        gender_v  = 1 if gender == "Masculino" else 0
        family_v  = 1 if family == "Sim" else 0
        favc_v    = 1 if favc == "Sim" else 0
        smoke_v   = 1 if smoke == "Sim" else 0
        scc_v     = 1 if scc == "Sim" else 0
        fcvc_v    = ["Raramente (1)", "Às vezes (2)", "Sempre (3)"].index(fcvc) + 1
        ncp_v     = ["1 refeição","2 refeições","3 refeições","4 ou mais"].index(ncp) + 1
        ch2o_v    = ["Menos de 1L","Entre 1L e 2L","Mais de 2L"].index(ch2o) + 1
        faf_v     = ["Nenhuma (0)","1-2x por semana (1)",
                     "3-4x por semana (2)","5x ou mais (3)"].index(faf)
        tue_v     = ["0-2 horas (0)","3-5 horas (1)","Mais de 5 horas (2)"].index(tue)
        caec_v    = ["Não","Às vezes","Frequentemente","Sempre"].index(caec)
        calc_v    = ["Não bebo","Às vezes","Frequentemente","Sempre"].index(calc)

        mtrans_map = {
            "Carro": "Automobile", "Moto": "Motorbike", "Bicicleta": "Bike",
            "Transporte Público": "Public_Transportation", "A pé": "Walking"
        }
        mtrans_v = le_mtrans.transform([mtrans_map[mtrans]])[0]

        bmi_v = round(weight / (height ** 2), 2)

        # Montar array na mesma ordem das features
        input_data = pd.DataFrame([[
            gender_v, age, height, weight, family_v, favc_v,
            fcvc_v, ncp_v, caec_v, smoke_v, ch2o_v, scc_v,
            faf_v, tue_v, calc_v, mtrans_v, bmi_v
        ]], columns=features)

        # Normalizar colunas contínuas
        cols_escala = ['Age', 'Height', 'Weight', 'BMI']
        input_data[cols_escala] = scaler.transform(input_data[cols_escala])

        # Previsão
        pred_encoded = modelo.predict(input_data)[0]
        pred_proba   = modelo.predict_proba(input_data)[0]
        pred_label   = le_target.inverse_transform([pred_encoded])[0]
        confianca    = pred_proba[pred_encoded] * 100

        label_pt, emoji, cor = OBESITY_LABELS[pred_label]

        st.divider()
        st.subheader("📋 Resultado do Diagnóstico")

        col_res1, col_res2, col_res3 = st.columns(3)
        col_res1.metric("Classificação", f"{emoji} {label_pt}")
        col_res2.metric("IMC Calculado", f"{bmi_v:.1f} kg/m²")
        col_res3.metric("Confiança do Modelo", f"{confianca:.1f}%")

        st.markdown(f"""
        <div style='background-color:{cor}22; border-left: 5px solid {cor};
                    padding: 15px; border-radius: 5px; margin-top: 10px;'>
            <strong>Recomendação Clínica:</strong><br>
            {RECOMENDACOES[pred_label]}
        </div>
        """, unsafe_allow_html=True)

        # Gráfico de probabilidades
        st.subheader("📈 Probabilidade por Classe")
        classes_pt = [OBESITY_LABELS[c][0] for c in le_target.classes_]
        fig_prob = px.bar(
            x=classes_pt,
            y=pred_proba * 100,
            labels={'x': 'Classe', 'y': 'Probabilidade (%)'},
            color=pred_proba * 100,
            color_continuous_scale='RdYlGn_r',
            text=[f"{p*100:.1f}%" for p in pred_proba]
        )
        fig_prob.update_traces(textposition='outside')
        fig_prob.update_layout(showlegend=False, coloraxis_showscale=False,
                                height=400)
        st.plotly_chart(fig_prob, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PÁGINA 2 — DASHBOARD ANALÍTICO
# ══════════════════════════════════════════════════════════════
else:
    st.title("📊 Dashboard Analítico — Obesidade")
    st.markdown("Visão analítica dos dados utilizados para treinar o modelo preditivo.")
    st.divider()

    # ── KPIs ─────────────────────────────────────────────────
    total = len(df)
    pct_obesos = len(df[df['Obesity'].str.startswith('Obesity')]) / total * 100
    pct_sobrepeso = len(df[df['Obesity'].str.startswith('Overweight')]) / total * 100
    pct_normal = len(df[df['Obesity'] == 'Normal_Weight']) / total * 100
    bmi_medio = df['BMI'].mean()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total de Pacientes",   f"{total:,}")
    k2.metric("Com Obesidade",         f"{pct_obesos:.1f}%")
    k3.metric("Com Sobrepeso",         f"{pct_sobrepeso:.1f}%")
    k4.metric("IMC Médio",             f"{bmi_medio:.1f}")

    st.divider()

    # ── Linha 1: Distribuição da obesidade + Gênero ───────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribuição por Nível de Obesidade")
        contagem = df['Obesity'].value_counts().reset_index()
        contagem.columns = ['Classe', 'Quantidade']
        contagem['Classe_PT'] = contagem['Classe'].map(
            lambda x: OBESITY_LABELS.get(x, (x,'',''))[0])
        cores = [OBESITY_LABELS.get(c, ('','','#999'))[2]
                 for c in contagem['Classe']]
        fig1 = px.bar(contagem, x='Classe_PT', y='Quantidade',
                      color='Classe', color_discrete_sequence=cores,
                      text='Quantidade')
        fig1.update_traces(textposition='outside')
        fig1.update_layout(showlegend=False, height=380,
                           xaxis_title="Classe", yaxis_title="Pacientes")
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.subheader("Distribuição por Gênero e Obesidade")
        genero_ob = df.groupby(['Gender','Obesity']).size().reset_index(name='n')
        genero_ob['Classe_PT'] = genero_ob['Obesity'].map(
            lambda x: OBESITY_LABELS.get(x,(x,'',''))[0])
        fig2 = px.bar(genero_ob, x='Classe_PT', y='n', color='Gender',
                      barmode='group',
                      color_discrete_map={'Male':'#3498db','Female':'#e91e8c'},
                      labels={'n':'Pacientes','Classe_PT':'Classe','Gender':'Gênero'})
        fig2.update_layout(height=380)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Linha 2: IMC por classe + Idade ──────────────────────
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("IMC por Nível de Obesidade")
        ordem = ['Insufficient_Weight','Normal_Weight',
                 'Overweight_Level_I','Overweight_Level_II',
                 'Obesity_Type_I','Obesity_Type_II','Obesity_Type_III']
        df_ord = df.copy()
        df_ord['Obesity'] = pd.Categorical(df_ord['Obesity'],
                                            categories=ordem, ordered=True)
        df_ord = df_ord.sort_values('Obesity')
        df_ord['Classe_PT'] = df_ord['Obesity'].map(
            lambda x: OBESITY_LABELS.get(x,(x,'',''))[0])
        fig3 = px.box(df_ord, x='Classe_PT', y='BMI',
                      color='Obesity',
                      labels={'BMI':'IMC','Classe_PT':'Classe'})
        fig3.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("Distribuição de Idade por Classe")
        fig4 = px.violin(df_ord, x='Classe_PT', y='Age',
                         color='Obesity', box=True,
                         labels={'Age':'Idade','Classe_PT':'Classe'})
        fig4.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig4, use_container_width=True)

    # ── Linha 3: Hábitos ─────────────────────────────────────
    col5, col6 = st.columns(2)

    with col5:
        st.subheader("Atividade Física vs Nível de Obesidade")
        faf_map = {0:'Nenhuma', 1:'1-2x/sem', 2:'3-4x/sem', 3:'5x+/sem'}
        df_faf = df.copy()
        df_faf['FAF_label'] = df_faf['FAF'].map(faf_map)
        df_faf['Classe_PT'] = df_faf['Obesity'].map(
            lambda x: OBESITY_LABELS.get(x,(x,'',''))[0])
        fig5 = px.histogram(df_faf, x='Classe_PT', color='FAF_label',
                            barmode='stack',
                            labels={'Classe_PT':'Classe','count':'Pacientes',
                                    'FAF_label':'Atividade Física'},
                            category_orders={'FAF_label':['Nenhuma','1-2x/sem',
                                                           '3-4x/sem','5x+/sem']})
        fig5.update_layout(height=380)
        st.plotly_chart(fig5, use_container_width=True)

    with col6:
        st.subheader("Histórico Familiar x Obesidade")
        df_fam = df.groupby(['family_history','Obesity']).size().reset_index(name='n')
        df_fam['Classe_PT'] = df_fam['Obesity'].map(
            lambda x: OBESITY_LABELS.get(x,(x,'',''))[0])
        df_fam['Histórico'] = df_fam['family_history'].map(
            {'yes':'Com histórico','no':'Sem histórico'})
        fig6 = px.bar(df_fam, x='Classe_PT', y='n',
                      color='Histórico', barmode='group',
                      labels={'n':'Pacientes','Classe_PT':'Classe'},
                      color_discrete_map={
                          'Com histórico':'#e74c3c',
                          'Sem histórico':'#2ecc71'})
        fig6.update_layout(height=380)
        st.plotly_chart(fig6, use_container_width=True)

    # ── Linha 4: Importância das features ────────────────────
    st.divider()
    st.subheader("🏆 Importância das Features no Modelo Preditivo")

    importances = modelo.feature_importances_
    feat_imp = pd.DataFrame({
        'Feature': features,
        'Importância': importances
    }).sort_values('Importância', ascending=True)

    feat_imp['Feature_PT'] = feat_imp['Feature'].map({
        'BMI':'IMC (calculado)', 'Weight':'Peso', 'Age':'Idade',
        'Height':'Altura', 'Gender':'Gênero', 'family_history':'Histórico Familiar',
        'FAVC':'Come Calóricos', 'FCVC':'Come Vegetais', 'NCP':'Nº Refeições',
        'CAEC':'Come entre Refeições', 'SMOKE':'Fuma', 'CH2O':'Água/dia',
        'SCC':'Monitora Calorias', 'FAF':'Atividade Física',
        'TUE':'Tempo em Telas', 'CALC':'Álcool', 'MTRANS':'Transporte'
    })

    fig7 = px.bar(feat_imp, x='Importância', y='Feature_PT',
                  orientation='h', text=feat_imp['Importância'].map('{:.3f}'.format),
                  color='Importância', color_continuous_scale='Viridis')
    fig7.update_traces(textposition='outside')
    fig7.update_layout(height=500, coloraxis_showscale=False,
                       yaxis_title="", xaxis_title="Importância")
    st.plotly_chart(fig7, use_container_width=True)

    st.info("""
    💡 **Insight Principal:** O IMC (calculado a partir de Peso e Altura) é responsável por
    **42,8%** da decisão do modelo, seguido pelo Peso (**22,5%**). Isso confirma que os
    indicadores antropométricos são os maiores preditores de obesidade — alinhado com a
    prática clínica. Fatores comportamentais como atividade física e alimentação complementam
    o diagnóstico, especialmente em casos limítrofes.
    """)