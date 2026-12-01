"""Русскоязычная панель анализа риска транзакций."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from fraud_intelligence.data import NUMERIC_FEATURES
from fraud_intelligence.monitoring import build_drift_report
from fraud_intelligence.predict import score_transactions

st.set_page_config(page_title="Контроль финансовых рисков", page_icon="🛡️", layout="wide")

st.sidebar.title("Настройки интерфейса")
theme = st.sidebar.radio("Цветовая тема", ["Светлая", "Тёмная"], horizontal=True)
if theme == "Светлая":
    background, foreground, panel, border = "#FFFFFF", "#172033", "#F4F7FB", "#DCE3EC"
else:
    background, foreground, panel, border = "#111827", "#F3F4F6", "#1F2937", "#374151"

st.markdown(
    f"""
    <style>
    .stApp, [data-testid="stAppViewContainer"] {{
        background: {background} !important; color: {foreground} !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        background: {panel} !important; border-right: 1px solid {border};
    }}
    [data-testid="stHeader"] {{ background: {background} !important; }}
    [data-testid="stMarkdownContainer"], [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"], label, p, h1, h2, h3 {{
        color: {foreground} !important;
    }}
    [data-testid="stMetric"], [data-testid="stDataFrame"], [data-testid="stFileUploader"] {{
        border: 1px solid {border}; border-radius: 12px; padding: 8px;
        background: {panel};
    }}
    div[data-baseweb="select"] > div, .stTextInput input {{
        background: {panel}; color: {foreground};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛡️ Контроль финансовых рисков")
st.caption("Обнаружение подозрительных транзакций · оценка стоимости ошибок · мониторинг данных")

model_path = Path("models/fraud_pipeline.joblib")
metadata_path = Path("models/metadata.json")
reference_path = Path("models/reference_features.csv")
data_path = Path("data/transactions.csv")

if not all(path.exists() for path in (model_path, metadata_path, reference_path, data_path)):
    st.warning("Модель ещё не обучена. Выполни команду обучения из README.md.")
    st.stop()

metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
metrics = metadata["test_metrics"]
st.sidebar.subheader("Сценарий")
model_labels = {
    "logistic_regression": "Логистическая регрессия",
    "random_forest": "Случайный лес",
    "hist_gradient_boosting": "Градиентный бустинг",
}
st.sidebar.write(f"Модель: **{model_labels.get(metadata['model_name'], metadata['model_name'])}**")
st.sidebar.write(f"Порог риска: **{metadata['threshold']:.3f}**")

c1, c2, c3, c4 = st.columns(4)
c1.metric("PR-AUC на тесте", f'{metrics["pr_auc"]:.3f}')
c2.metric("ROC-AUC на тесте", f'{metrics["roc_auc"]:.3f}')
c3.metric("Полнота мошенничества", f'{metrics["recall"]:.1%}')
c4.metric("Стоимость ошибок / 1000", f'{metrics["cost_per_1000"]:.1f}')

source = pd.read_csv(data_path)
upload = st.file_uploader("Загрузить новые транзакции (CSV)", type=["csv"])
input_frame = pd.read_csv(upload) if upload is not None else source.drop(
    columns=["is_fraud"], errors="ignore"
)
scored = score_transactions(input_frame)
merchant_translation = {
    "grocery": "Продукты",
    "electronics": "Электроника",
    "travel": "Путешествия",
    "digital_goods": "Цифровые товары",
    "fuel": "Топливо",
    "fashion": "Одежда и аксессуары",
}
channel_translation = {
    "pos": "Терминал",
    "ecommerce": "Интернет-магазин",
    "mobile": "Мобильное приложение",
}
scored["категория_продавца"] = scored["merchant_category"].map(
    merchant_translation
).fillna(scored["merchant_category"])
scored["канал_оплаты"] = scored["channel"].map(channel_translation).fillna(
    scored["channel"]
)

st.subheader("Очередь проверки")
high_risk = scored[scored["уровень_риска"].isin(["Высокий", "Критический"])]
st.write(f"Операций для дополнительной проверки: **{len(high_risk):,}**")
st.dataframe(
    scored[["transaction_id", "timestamp", "amount", "категория_продавца", "канал_оплаты",
            "вероятность_мошенничества", "уровень_риска", "флаг_модели", "причины_риска"]]
    .head(100)
    .rename(columns={
        "transaction_id": "ID операции",
        "timestamp": "Дата и время",
        "amount": "Сумма операции",
        "категория_продавца": "Категория продавца",
        "канал_оплаты": "Канал оплаты",
        "вероятность_мошенничества": "Вероятность мошенничества",
        "уровень_риска": "Уровень риска",
        "флаг_модели": "Решение модели",
        "причины_риска": "Причины риска",
    }),
    use_container_width=True,
)
st.download_button(
    "Скачать очередь проверки",
    scored.to_csv(index=False).encode("utf-8"),
    file_name="Очередь_проверки.csv",
    mime="text/csv",
)

st.subheader("Распределение уровня риска")
st.bar_chart(scored["уровень_риска"].value_counts())

st.subheader("Факторы, влияющие на качество модели")
importance_path = Path("reports/feature_importance.csv")
if importance_path.exists():
    feature_labels = {
        "amount": "Сумма операции",
        "hour": "Час операции",
        "day_of_week": "День недели",
        "account_age_days": "Возраст аккаунта",
        "tx_count_1h": "Число операций за час",
        "tx_count_24h": "Число операций за сутки",
        "country_mismatch": "Несовпадение страны",
        "device_new": "Новое устройство",
        "card_present": "Наличие карты",
        "merchant_category": "Категория продавца",
        "channel": "Канал оплаты",
    }
    importance = pd.read_csv(importance_path).head(10).sort_values("importance_mean")
    importance["Признак"] = importance["feature"].map(feature_labels).fillna(importance["feature"])
    st.bar_chart(importance.set_index("Признак")["importance_mean"])

st.subheader("Мониторинг изменения данных")
reference = pd.read_csv(reference_path)
drift = build_drift_report(reference, scored, NUMERIC_FEATURES)
st.dataframe(drift, use_container_width=True)

st.info(
    "Причины риска в карточках — прозрачные правила по отдельным признакам, а не доказательство "
    "причинности. PSI показывает изменение распределения, но не заменяет проверку качества "
    "по фактическим результатам расследований."
)
