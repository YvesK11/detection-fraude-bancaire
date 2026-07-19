"""
Application Streamlit — Détection de Fraude Bancaire
Auteur : Kasongo
Description : Tableau de bord d'exploration et modèle de Machine Learning
              pour détecter les transactions bancaires suspectes.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ----------------------------------------------------------------------------
# Configuration de la page
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Détection de Fraude Bancaire",
    page_icon="🏦",
    layout="wide",
)

DATA_PATH = "data/Bank_transaction_scenario1.csv"


# ----------------------------------------------------------------------------
# Chargement des données
# ----------------------------------------------------------------------------
@st.cache_data
def load_data(file) -> pd.DataFrame:
    df = pd.read_csv(file, sep=";")
    df.columns = [c.strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Montant"] = pd.to_numeric(df["Montant"], errors="coerce")
    df["Heure"] = df["Date"].dt.hour
    df["Jour_semaine"] = df["Date"].dt.day_name()
    df = df.dropna(subset=["Date", "Montant", "Target"])
    return df


st.sidebar.title("🏦 Détection de Fraude")
st.sidebar.markdown("Charger un fichier de transactions (`;` comme séparateur) "
                     "ou utiliser le jeu de données fourni par défaut.")

uploaded_file = st.sidebar.file_uploader("Fichier CSV", type=["csv"])

try:
    if uploaded_file is not None:
        df = load_data(uploaded_file)
    else:
        df = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(
        f"Fichier introuvable : `{DATA_PATH}`. "
        "Placez `Bank_transaction_scenario1.csv` dans le dossier `data/`, "
        "ou chargez un fichier via la barre latérale."
    )
    st.stop()

# ----------------------------------------------------------------------------
# Filtres
# ----------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("Filtres")

types_sel = st.sidebar.multiselect(
    "Type de transaction",
    options=sorted(df["Type de transaction"].dropna().unique()),
    default=sorted(df["Type de transaction"].dropna().unique()),
)
statuts_sel = st.sidebar.multiselect(
    "Statut opération",
    options=sorted(df["Status operation"].dropna().unique()),
    default=sorted(df["Status operation"].dropna().unique()),
)
locs_sel = st.sidebar.multiselect(
    "Localisation",
    options=sorted(df["Localisation"].dropna().unique()),
    default=sorted(df["Localisation"].dropna().unique()),
)

date_min, date_max = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input(
    "Période", value=(date_min, date_max), min_value=date_min, max_value=date_max
)

mask = (
    df["Type de transaction"].isin(types_sel)
    & df["Status operation"].isin(statuts_sel)
    & df["Localisation"].isin(locs_sel)
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = date_range
    mask &= (df["Date"].dt.date >= start) & (df["Date"].dt.date <= end)

df_f = df[mask].copy()

# ----------------------------------------------------------------------------
# En-tête + KPIs
# ----------------------------------------------------------------------------
st.title("🏦 Tableau de bord — Détection de Fraude Bancaire")
st.caption(
    "Exploration des transactions et modèle de Machine Learning pour "
    "identifier les opérations suspectes."
)

total_tx = len(df_f)
total_suspect = int((df_f["Target"] == "Suspect").sum())
taux_fraude = (total_suspect / total_tx * 100) if total_tx else 0
montant_total = df_f["Montant"].sum()
montant_moyen_suspect = df_f.loc[df_f["Target"] == "Suspect", "Montant"].mean() if total_suspect else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions (filtrées)", f"{total_tx:,}".replace(",", " "))
c2.metric("Transactions suspectes", f"{total_suspect:,}".replace(",", " "))
c3.metric("Taux de fraude", f"{taux_fraude:.1f} %")
c4.metric("Montant moyen (suspect)", f"{montant_moyen_suspect:,.0f} FCFA".replace(",", " "))

st.markdown("---")

# ----------------------------------------------------------------------------
# Onglets
# ----------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Vue d'ensemble", "🔎 Exploration", "🤖 Modèle ML", "🚨 Transactions suspectes"]
)

# --- Onglet 1 : Vue d'ensemble ----------------------------------------------
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            df_f,
            names="Target",
            title="Répartition Normal / Suspect",
            color="Target",
            color_discrete_map={"Normal": "#2ecc71", "Suspect": "#e74c3c"},
            hole=0.4,
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        df_time = (
            df_f.groupby([df_f["Date"].dt.date, "Target"])
            .size()
            .reset_index(name="count")
        )
        fig = px.line(
            df_time,
            x="Date",
            y="count",
            color="Target",
            title="Évolution du nombre de transactions dans le temps",
            color_discrete_map={"Normal": "#2ecc71", "Suspect": "#e74c3c"},
        )
        st.plotly_chart(fig, use_container_width=True)

# --- Onglet 2 : Exploration --------------------------------------------------
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df_f,
            x="Type de transaction",
            color="Target",
            barmode="group",
            title="Transactions par type",
            color_discrete_map={"Normal": "#2ecc71", "Suspect": "#e74c3c"},
        )
        st.plotly_chart(fig, use_container_width=True)

        fig = px.histogram(
            df_f,
            x="Status operation",
            color="Target",
            barmode="group",
            title="Transactions par statut d'opération",
            color_discrete_map={"Normal": "#2ecc71", "Suspect": "#e74c3c"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            df_f,
            x="Localisation",
            color="Target",
            barmode="group",
            title="Transactions par localisation",
            color_discrete_map={"Normal": "#2ecc71", "Suspect": "#e74c3c"},
        )
        st.plotly_chart(fig, use_container_width=True)

        fig = px.box(
            df_f,
            x="Target",
            y="Montant",
            color="Target",
            title="Distribution des montants (Normal vs Suspect)",
            color_discrete_map={"Normal": "#2ecc71", "Suspect": "#e74c3c"},
        )
        st.plotly_chart(fig, use_container_width=True)

# --- Onglet 3 : Modèle ML -----------------------------------------------------
with tab3:
    st.subheader("Entraînement d'un modèle de classification (Random Forest)")
    st.write(
        "Le modèle apprend à distinguer les transactions **Normal** des "
        "transactions **Suspect** à partir du type de transaction, du statut, "
        "de la localisation, du montant et de l'heure de l'opération."
    )

    @st.cache_resource
    def train_model(data: pd.DataFrame):
        work = data.copy()
        encoders = {}
        for col in ["Type de transaction", "Status operation", "Localisation"]:
            le = LabelEncoder()
            work[col + "_enc"] = le.fit_transform(work[col].astype(str))
            encoders[col] = le

        features = [
            "Type de transaction_enc",
            "Status operation_enc",
            "Localisation_enc",
            "Montant",
            "Heure",
        ]
        X = work[features]
        y = (work["Target"] == "Suspect").astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, class_weight="balanced"
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
        }
        cm = confusion_matrix(y_test, y_pred)
        importances = pd.Series(clf.feature_importances_, index=features).sort_values(
            ascending=False
        )
        return clf, encoders, metrics, cm, importances

    if total_tx < 30 or total_suspect < 5:
        st.warning(
            "Pas assez de données (après filtrage) pour entraîner un modèle fiable. "
            "Élargissez les filtres dans la barre latérale."
        )
    else:
        with st.spinner("Entraînement du modèle en cours..."):
            clf, encoders, metrics, cm, importances = train_model(df_f)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']*100:.1f} %")
        m2.metric("Précision", f"{metrics['precision']*100:.1f} %")
        m3.metric("Rappel", f"{metrics['recall']*100:.1f} %")
        m4.metric("F1-score", f"{metrics['f1']*100:.1f} %")

        col1, col2 = st.columns(2)
        with col1:
            fig = px.imshow(
                cm,
                text_auto=True,
                x=["Normal (préd.)", "Suspect (préd.)"],
                y=["Normal (réel)", "Suspect (réel)"],
                color_continuous_scale="Blues",
                title="Matrice de confusion",
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.bar(
                importances.reset_index(),
                x=0,
                y="index",
                orientation="h",
                title="Importance des variables",
                labels={"0": "Importance", "index": "Variable"},
            )
            st.plotly_chart(fig, use_container_width=True)

        st.info(
            "⚠️ Modèle pédagogique entraîné en direct dans l'application, à des fins "
            "de démonstration. Pour un usage en production, entraîner et versionner "
            "le modèle séparément."
        )

# --- Onglet 4 : Transactions suspectes ---------------------------------------
with tab4:
    st.subheader(f"🚨 {total_suspect} transaction(s) suspecte(s) détectée(s)")
    df_suspect = df_f[df_f["Target"] == "Suspect"].sort_values("Date", ascending=False)
    st.dataframe(df_suspect, use_container_width=True, height=450)

    csv_export = df_suspect.to_csv(index=False, sep=";").encode("utf-8")
    st.download_button(
        "📥 Télécharger les transactions suspectes (CSV)",
        data=csv_export,
        file_name="transactions_suspectes.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption(
    f"Données chargées : {len(df)} transactions totales · "
    f"Dernière mise à jour de l'app : {datetime.now().strftime('%d/%m/%Y %H:%M')}"
)
