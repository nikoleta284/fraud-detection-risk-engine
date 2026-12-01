"""Русскоязычная панель анализа риска транзакций."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from fraud_intelligence.data import NUMERIC_FEATURES
from fraud_intelligence.monitoring import build_drift_report
from fraud_intelligence.predict import score_transactions


def apply_dashboard_style(project_name: str, icon: str) -> str:
    """Настройка темы, фирменной панели и навигации."""
    st.sidebar.markdown(
        f'<div class="brand-lockup"><div class="brand-mark">{icon}</div>'
        f'<div><div class="brand-name">DATA LAB</div>'
        f'<div class="brand-caption">{project_name}</div></div></div>',
        unsafe_allow_html=True,
    )
    theme = st.sidebar.radio(
        "Цветовая тема",
        ["Светлая", "Тёмная"],
        horizontal=True,
        key="dashboard_theme",
    )
    if theme == "Светлая":
        palette = {
            "__BG__": "#F3F6FB",
            "__FG__": "#18243A",
            "__CARD__": "#FFFFFF",
            "__SIDE__": "#EAF0F8",
            "__BORDER__": "#DFE7F1",
            "__MUTED__": "#718096",
            "__SOFT__": "#E8F0FB",
        }
    else:
        palette = {
            "__BG__": "#0B1220",
            "__FG__": "#ECF2FF",
            "__CARD__": "#121D30",
            "__SIDE__": "#0D1728",
            "__BORDER__": "#26354D",
            "__MUTED__": "#9AABC4",
            "__SOFT__": "#1A2B45",
        }
    css = """
    <style>
    :root {
      --bg: __BG__; --fg: __FG__; --card: __CARD__; --side: __SIDE__;
      --border: __BORDER__; --muted: __MUTED__; --soft: __SOFT__;
      --accent: #4F8DF7; --accent2: #78B8FF;
    }
    .stApp, [data-testid="stAppViewContainer"] { background: var(--bg); color: var(--fg); }
    [data-testid="stAppViewContainer"] .main .block-container {
      max-width: 1480px; padding-top: 1.8rem; padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--border); }
    [data-testid="stSidebar"] > div:first-child { background: var(--side); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] strong, label, .stCaption {
      color: var(--fg);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--fg); }
    [data-testid="stSidebar"] label { color: var(--muted) !important; font-weight: 600; }
    h1, h2, h3 { color: var(--fg); letter-spacing: -0.035em; }
    [data-testid="stMetric"] {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 17px; padding: 17px 19px; min-height: 112px;
      box-shadow: 0 5px 18px rgba(20, 42, 75, 0.035);
    }
    [data-testid="stMetricLabel"] p {
      color: var(--muted) !important; font-size: 0.82rem; font-weight: 650;
    }
    [data-testid="stMetricValue"] { color: var(--fg) !important; font-weight: 780; }
    [data-testid="stMetricDelta"] { font-size: 0.78rem; }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
      border: 1px solid var(--border); border-radius: 14px; overflow: hidden;
    }
    [data-testid="stFileUploader"], [data-testid="stAlert"] { border-radius: 14px; }
    div[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea {
      background: var(--card); color: var(--fg); border-color: var(--border);
    }
    [data-testid="stRadio"] > div { gap: 0.35rem; }
    [data-testid="stRadio"] label {
      background: var(--card); border: 1px solid var(--border);
      padding: 0.35rem 0.65rem; border-radius: 10px;
    }
    .stButton button, .stDownloadButton button {
      border-radius: 11px; border: 1px solid #4F8DF7;
      background: #4F8DF7; color: white; font-weight: 650;
      padding: 0.55rem 1rem;
    }
    .stButton button:hover, .stDownloadButton button:hover {
      background: #3478E5; border-color: #3478E5; color: white;
    }
    .brand-lockup { display:flex; align-items:center; gap:11px; padding: 8px 2px 22px; }
    .brand-mark {
      width:42px; height:42px; display:flex; align-items:center; justify-content:center;
      border-radius:13px; background:linear-gradient(145deg,#4F8DF7,#83B9FF);
      color:#fff; font-size:21px; box-shadow:0 7px 16px rgba(79,141,247,.25);
    }
    .brand-name { color:var(--fg); font-weight:850; letter-spacing:.12em; font-size:13px; }
    .brand-caption { color:var(--muted); font-size:11px; margin-top:2px; }
    .hero {
      display:flex; align-items:center; justify-content:space-between; gap:24px;
      padding:27px 31px; border-radius:22px; margin:4px 0 25px;
      color:#fff; background:linear-gradient(115deg,#10203B 0%,#1D3D68 62%,#28558D 100%);
      box-shadow:0 13px 30px rgba(18,45,82,.16);
    }
    .hero-kicker { color:#9CC7FF; font-size:11px; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
    .hero-title { color:#fff; font-size:29px; line-height:1.16; font-weight:800; letter-spacing:-.04em; margin:8px 0 7px; }
    .hero-subtitle { color:#D5E4F8; font-size:13px; line-height:1.55; max-width:760px; }
    .hero-icon {
      min-width:68px; width:68px; height:68px; border-radius:21px;
      display:flex; align-items:center; justify-content:center; font-size:31px;
      background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18);
    }
    .section-heading { margin:8px 0 14px; }
    .section-kicker { color:var(--accent); font-size:10px; font-weight:850; letter-spacing:.14em; text-transform:uppercase; }
    .section-title { color:var(--fg); font-size:21px; font-weight:780; letter-spacing:-.03em; margin:4px 0 2px; }
    .section-caption { color:var(--muted); font-size:12px; }
    .soft-note {
      background:var(--soft); border:1px solid var(--border); border-radius:14px;
      padding:13px 16px; color:var(--fg); font-size:12px; line-height:1.55;
    }
    div[data-testid="stVerticalBlock"] > div:has(> div.element-container .section-heading) { gap:0; }
    @media (max-width: 800px) {
      .hero { padding:22px; }
      .hero-title { font-size:23px; }
      .hero-icon { min-width:54px; width:54px; height:54px; }
    }
    </style>
    """
    for token, value in palette.items():
        css = css.replace(token, value)
    st.markdown(css, unsafe_allow_html=True)
    st.sidebar.markdown("---")
    st.sidebar.caption("ПОРТФОЛИО · DATA SCIENCE")
    return theme


def render_hero(kicker: str, title: str, subtitle: str, icon: str) -> None:
    st.markdown(
        f'<div class="hero"><div><div class="hero-kicker">{kicker}</div>'
        f'<div class="hero-title">{title}</div><div class="hero-subtitle">{subtitle}</div>'
        f'</div><div class="hero-icon">{icon}</div></div>',
        unsafe_allow_html=True,
    )


def section_heading(title: str, caption: str, kicker: str = "АНАЛИТИКА") -> None:
    st.markdown(
        f'<div class="section-heading"><div class="section-kicker">{kicker}</div>'
        f'<div class="section-title">{title}</div><div class="section-caption">{caption}</div></div>',
        unsafe_allow_html=True,
    )


def render_metrics(items: list[tuple[str, str, str | None]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, delta) in zip(columns, items):
        with column:
            st.metric(label, value, delta)

st.set_page_config(page_title="Контроль финансовых рисков", page_icon="🛡️", layout="wide")
apply_dashboard_style("Fraud Risk Engine", "🛡️")
render_hero(
    "FRAUD  /  RISK INTELLIGENCE",
    "Контроль финансовых рисков",
    "Скоринг транзакций, стоимость ошибок, очередь расследований и мониторинг сдвига данных",
    "🛡️",
)

# Автоматическая подготовка демонстрационных артефактов при первом запуске в облаке.
_required_artifacts = ["models/fraud_pipeline.joblib","models/metadata.json","models/reference_features.csv","data/transactions.csv","reports/feature_importance.csv"]
if not all(Path(path).exists() for path in _required_artifacts):
    try:
        with st.spinner("Создаём синтетические транзакции и обучаем модель риска…"):
            from fraud_intelligence.train import run_training
            run_training(rows=6000, seed=42)
    except Exception as error:
        st.error("Не удалось автоматически подготовить демонстрационную модель.")
        st.exception(error)
        st.stop()

model_path = Path("models/fraud_pipeline.joblib")
metadata_path = Path("models/metadata.json")
reference_path = Path("models/reference_features.csv")
data_path = Path("data/transactions.csv")
if not all(path.exists() for path in (model_path, metadata_path, reference_path, data_path)):
    st.warning("Модель ещё не обучена. Выполни команду обучения из README.md.")
    st.stop()

metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
metrics = metadata["test_metrics"]
model_labels = {
    "logistic_regression": "Логистическая регрессия",
    "random_forest": "Случайный лес",
    "hist_gradient_boosting": "Градиентный бустинг",
}
st.sidebar.markdown("### Сценарий")
st.sidebar.write(f"**{model_labels.get(metadata['model_name'], metadata['model_name'])}**")
st.sidebar.caption(f"Порог риска: {metadata['threshold']:.3f}")
section = st.sidebar.radio(
    "РАЗДЕЛ",
    ["Обзор", "Очередь проверки", "Объяснимость и контроль"],
    label_visibility="collapsed",
)
upload = st.sidebar.file_uploader("Загрузить транзакции (CSV)", type=["csv"])
source = pd.read_csv(data_path)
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
high_risk = scored[scored["уровень_риска"].isin(["Высокий", "Критический"])]

importance_path = Path("reports/feature_importance.csv")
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
importance = None
if importance_path.exists():
    importance = pd.read_csv(importance_path).head(10).sort_values("importance_mean")
    importance["Признак"] = importance["feature"].map(feature_labels).fillna(
        importance["feature"]
    )

if section == "Обзор":
    section_heading("Сводка транзакций", "Качество модели и объём операций, требующих внимания")
    render_metrics([
        ("PR-AUC · тест", f'{metrics["pr_auc"]:.3f}', None),
        ("ROC-AUC · тест", f'{metrics["roc_auc"]:.3f}', None),
        ("Полнота мошенничества", f'{metrics["recall"]:.1%}', None),
        ("Стоимость ошибок / 1000", f'{metrics["cost_per_1000"]:.1f}', None),
    ])
    st.markdown("")
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        section_heading("Уровни риска", "Распределение операций по результату скоринга", "МОНИТОРИНГ")
        risk_counts = (
            scored["уровень_риска"]
            .value_counts()
            .reindex(["Критический", "Высокий", "Средний", "Низкий"], fill_value=0)
        )
        st.bar_chart(risk_counts)
    with right:
        section_heading("Сумма операций по категориям", "Группировка по типу продавца", "ТРАНЗАКЦИИ")
        st.bar_chart(scored.groupby("категория_продавца")["amount"].sum().sort_values(
            ascending=False
        ))
    st.markdown(
        f'<div class="soft-note">Для дополнительной проверки отобрано '
        f'<b>{len(high_risk):,}</b> операций с высоким или критическим уровнем риска. '
        f'Скоринг — инструмент приоритизации, а не автоматическое доказательство мошенничества.</div>',
        unsafe_allow_html=True,
    )

elif section == "Очередь проверки":
    section_heading("Очередь расследований", "Сначала показываются транзакции с самой высокой оценкой риска")
    render_metrics([
        ("Всего операций", f"{len(scored):,}", None),
        ("Высокий и критический риск", f"{len(high_risk):,}", None),
        ("Средняя сумма", f'{scored["amount"].mean():,.2f}', None),
    ])
    queue = scored.sort_values("вероятность_мошенничества", ascending=False)
    display = queue[[
        "transaction_id", "timestamp", "amount", "категория_продавца", "канал_оплаты",
        "вероятность_мошенничества", "уровень_риска", "флаг_модели", "причины_риска",
    ]].rename(columns={
        "transaction_id": "ID операции",
        "timestamp": "Дата и время",
        "amount": "Сумма",
        "категория_продавца": "Категория",
        "канал_оплаты": "Канал",
        "вероятность_мошенничества": "Вероятность риска",
        "уровень_риска": "Уровень риска",
        "флаг_модели": "Решение модели",
        "причины_риска": "Факторы для проверки",
    })
    st.dataframe(display.head(200), use_container_width=True, hide_index=True)
    st.download_button(
        "Скачать очередь проверки",
        queue.to_csv(index=False).encode("utf-8"),
        file_name="Очередь_проверки.csv",
        mime="text/csv",
    )

else:
    section_heading("Объяснимость и мониторинг", "Факторы модели и изменения входящих данных")
    render_metrics([
        ("Выбранный алгоритм", model_labels.get(metadata["model_name"], metadata["model_name"]), None),
        ("Порог решения", f'{metadata["threshold"]:.3f}', None),
        ("Признаков под мониторингом", str(len(NUMERIC_FEATURES)), None),
    ])
    if importance is not None:
        section_heading("Важность признаков", "Permutation importance — вклад признаков в качество модели", "ОБЪЯСНИМОСТЬ")
        st.bar_chart(importance.set_index("Признак")["importance_mean"])
    reference = pd.read_csv(reference_path)
    drift = build_drift_report(reference, scored, NUMERIC_FEATURES)
    st.markdown("#### Мониторинг изменения данных")
    st.dataframe(drift, use_container_width=True, hide_index=True)
    st.info(
        "Причины риска в очереди — прозрачные правила по отдельным признакам, а не "
        "доказательство причинности. PSI показывает изменение распределения и не заменяет "
        "проверку по подтверждённым результатам расследований."
    )
