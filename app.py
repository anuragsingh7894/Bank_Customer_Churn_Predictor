from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "bank_churn_low_loss.keras"
PREPROCESSOR_PATH = ROOT / "preprocessor.joblib"
BOUNDS_PATH = ROOT / "outlier_bounds.joblib"
METADATA_PATH = ROOT / "model_metadata.joblib"
DATA_PATH = ROOT / "Churn Modeling.csv"

st.set_page_config(
    page_title="Access Bank | Customer Churn Prediction",
    page_icon="A",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def add_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        :root {
            --wine: #a0004c;
            --magenta: #c9005a;
            --pink: #f9e9f2;
            --ink: #251b24;
            --muted: #554a53;
        }
        html, body, [class*="css"], .stApp {
            font-family: Inter, Arial, sans-serif;
            color: var(--ink);
        }
        .stApp {
            background:
                radial-gradient(ellipse at 82% 23%, rgba(251, 198, 226, .42), transparent 38%),
                linear-gradient(180deg, #fff8fc 0%, #fffafd 68%, #fff 100%);
        }
        [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSkipLink"], footer {visibility: hidden; height: 0;}
        .block-container {max-width: 1327px; padding: 0 1.5rem 2rem; }
        .skip-link {
            position:fixed; top:0; left:0; width:100vw; z-index:100000;
            display: block; box-sizing:border-box; height: 27px; padding: 5px 35px;
            background: #fff0f8; color: var(--wine) !important; font-size: 12px; font-weight: 700;
            text-decoration: none !important;
        }
        .stMarkdown:has(.skip-link), .stMarkdown:has(.skip-link) p {margin:0 !important;}
        .st-key-brandbar {
            position:relative !important; left:calc(50% - 50vw) !important; transform:none !important;
            width:100vw !important; max-width:none !important; min-height:78px; margin:-15px 0 0 !important;
            padding: 25px max(2rem, calc((100vw - 1456px) / 2)) 24px;
            color: white; background: linear-gradient(100deg, #a4004e, #9a0047 68%, #85003d);
            border-radius: 0 0 0 28px;
        }
        .st-key-brandbar [data-testid="stHorizontalBlock"] {align-items:center; gap:8px;}
        .brand-name {display:flex; align-items:center; gap:10px; white-space:nowrap; min-width: 248px;}
        .brand-name span {font-weight:800; font-size:20px; letter-spacing:-.7px;}
        .brand-name svg {width:44px; height:42px;}
        .nav-wrap {margin-top: 3px;}
        .st-key-nav_home button, .st-key-nav_predict button, .st-key-nav_insights button,
        .st-key-nav_performance button, .st-key-nav_about button, .st-key-nav_help button,
        .st-key-nav_profile button {
            min-height: 38px; border: 0; border-radius: 12px; padding: 0 13px;
            color: white; background: transparent; font-size: 13px; font-weight: 700;
            white-space: nowrap;
        }
        .st-key-nav_home button:hover, .st-key-nav_predict button:hover,
        .st-key-nav_insights button:hover, .st-key-nav_performance button:hover,
        .st-key-nav_about button:hover, .st-key-nav_help button:hover,
        .st-key-nav_profile button:hover {color: var(--wine); background:#fff;}
        .st-key-nav_home button[kind="primary"], .st-key-nav_predict button[kind="primary"],
        .st-key-nav_insights button[kind="primary"], .st-key-nav_performance button[kind="primary"],
        .st-key-nav_about button[kind="primary"] {color:var(--wine); background:#fff;}
        .hero {
            box-sizing:border-box; position:relative; isolation:isolate; height:260px; min-height:260px; margin-top:5px;
            padding:27px 4.2% 15px; display:grid; grid-template-columns: 1.08fr .92fr;
            align-items:start; overflow:hidden; border-radius:0 0 22px 22px;
            background:
                radial-gradient(ellipse at 83% 48%, rgba(248, 192, 222, .82), transparent 38%),
                linear-gradient(105deg, #fffafd, #fff2f9 69%, #f9e5f1);
        }
        .hero:after {
            content:""; position:absolute; z-index:-1; left:-7%; right:38%; bottom:-116px;
            height:180px; border:2px solid rgba(241, 130, 194, .37); border-radius:50%;
            transform:rotate(12deg); box-shadow:0 -16px 0 -14px #ef9ccc, 0 -34px 0 -32px #f4b4d7;
        }
        .hero-copy {max-width:640px; transform:translateY(12px);}
        .hero h1 {margin:0 0 8px; font-size:clamp(31px, 3.2vw, 43px); line-height:1.13;
            letter-spacing:-1.6px; font-weight:800;}
        .hero h1 em {color:var(--wine); font-style:italic; margin-right:.18em;}
        .hero p {max-width:610px; margin:0; color:#302832; font-size:19px; line-height:1.48;}
        .hero-visual {position:relative; height:220px; display:flex; align-items:center; justify-content:center; transform:translateY(-8px);}
        .device {position:relative; z-index:1; width:290px; transform:rotate(6deg);}
        .device-screen {height:175px; padding:14px; border:8px solid #45102f; border-bottom-width:12px;
            border-radius:15px 15px 7px 7px; color:white; background:linear-gradient(140deg,#d92783,#920044);
            box-shadow:0 12px 20px #8c004533;}
        .screen-heading {font-size:11px; font-weight:700; color:#ffe8f3;}
        .screen-users {display:inline-flex; align-items:center; justify-content:center; width:42px; height:34px;
            margin:12px 0 5px; border-radius:9px; color:white; font-size:17px; background:#f4519b;}
        .chart-bars {height:76px; display:flex; align-items:flex-end; gap:9px; padding:0 6px; border-bottom:2px solid #f79bc4;}
        .chart-bars i {display:block; width:28px; border-radius:4px 4px 0 0; background:#ffabd1;}
        .device-base {height:42px; margin:0 -29px; clip-path:polygon(8% 0,92% 0,100% 70%,95% 82%,5% 82%,0 70%);
            background:linear-gradient(110deg,#fff,#f8bdd9 48%,#fff);}
        .device-base:after {content:""; display:block; width:90px; height:7px; margin:auto; background:#eeb1d0; border-radius:0 0 8px 8px;}
        .risk-card {position:absolute; z-index:2; right:3%; top:45px; width:135px; padding:14px;
            border:1px solid #efb1d0; border-radius:17px; background:#fff4fa; transform:rotate(7deg);
            box-shadow:0 10px 24px #a0004c22;}
        .risk-card small {font-size:11px; font-weight:700; color:var(--wine);}
        .risk-card b {display:block; margin:5px 0 10px; font-size:27px; color:var(--wine);}
        .risk-meter {height:10px; border-radius:10px; background:#f5d7e6;}
        .risk-meter i {display:block; width:72%; height:100%; border-radius:10px; background:#bd0056;}
        .hero-actions {display:flex; gap:16px; margin-top:20px;}
        .hero-action {
            display:inline-flex; align-items:center; gap:12px; padding:12px 19px;
            border:1.5px solid var(--magenta); border-radius:15px; color:var(--wine);
            font-weight:750; font-size:15px; text-decoration:none; background:#fff;
        }
        .hero-action.primary {color:white; background:linear-gradient(105deg,#d0005c,#980045); border:0;}
        .feature-grid {display:grid; grid-template-columns:repeat(4,1fr); gap:18px; margin:0 0 14px;}
        .feature-card {
            min-height:95px; display:flex; gap:18px; align-items:center; padding:15px 20px;
            border:1px solid rgba(255,255,255,.9); border-radius:20px;
            background:rgba(255,255,255,.88); box-shadow:0 8px 18px rgba(129, 25, 77, .08);
        }
        .feature-icon {width:66px; height:60px; flex:none; display:grid; place-items:center;
            border-radius:18px; color:var(--magenta); background:#fff0f7;}
        .feature-icon span {font-size:32px; line-height:1; font-weight:600;}
        .feature-card b {display:block; font-size:15px; margin-bottom:5px;}
        .feature-card small {font-size:12px; line-height:1.5; color:#39313a;}
        .stats-strip {
            display:grid; grid-template-columns:repeat(4,1fr); align-items:center;
            min-height:80px; padding:10px 24px; color:#fff; border-radius:18px;
            background:linear-gradient(100deg,#c70059,#980046 58%,#c00057);
            box-shadow:0 9px 18px rgba(143,0,66,.14);
        }
        .stat {display:flex; align-items:center; gap:16px; padding:0 18px; min-height:48px;
            border-right:1px solid rgba(255,255,255,.25);}
        .stat:last-child {border:0;}
        .stat-icon {width:38px; flex:none; text-align:center; font-size:30px; line-height:1;}
        .stat strong {display:block; font-size:17px;}
        .stat span {display:block; margin-top:4px; font-size:12px; color:#ffe7f2;}
        .section-title {margin:12px 0 5px; font-size:30px; letter-spacing:-.7px;}
        .section-subtitle {color:var(--muted); margin:0 0 20px;}
        .result-card {
            padding:22px; border-radius:18px; background:#fff;
            border:1px solid #f3d9e7; box-shadow:0 8px 24px rgba(115,20,68,.08);
        }
        .risk-pill {display:inline-block; padding:7px 12px; border-radius:30px;
            color:#9a0047; background:#fff0f6; font-weight:700;}
        .st-key-cookie_banner {
            position:fixed !important; z-index:999999; right:16px; bottom:10px;
            width:min(870px, calc(100vw - 32px)); padding:10px 22px 6px;
            border:1px solid #f4e8ee; border-radius:19px;
            background:rgba(255,255,255,.98); box-shadow:0 8px 30px rgba(54,24,41,.16);
        }
        .cookie-title {color:var(--wine); font-size:16px; font-weight:800; margin:0 0 5px;}
        .cookie-copy {font-size:12px; line-height:1.55; margin:0 0 8px; color:#302832;}
        .st-key-cookie_accept button, .st-key-cookie_necessary button, .st-key-cookie_settings button {
            min-height:34px; padding:0 10px; border-radius:11px; font-weight:700; font-size:11px;
            white-space:nowrap;
        }
        .st-key-cookie_accept button {background:var(--wine); border-color:var(--wine); color:white;}
        .st-key-cookie_necessary button, .st-key-cookie_settings button {color:var(--wine); border-color:var(--magenta); background:white;}
        .st-key-predict_button button {background:var(--wine); border-color:var(--wine); color:#fff;}
        @media (max-width: 1100px) {
            .st-key-brandbar {padding-left:1rem; padding-right:1rem;}
            .brand-name {min-width:170px;} .brand-name span {font-size:16px;}
            .st-key-brandbar [data-testid="column"] {padding:0 2px;}
            .hero {grid-template-columns:1fr .75fr; height:auto; min-height:290px; padding:30px 3%;}
            .feature-grid {grid-template-columns:repeat(2,1fr);}
            .stats-strip {grid-template-columns:repeat(2,1fr); gap:8px;}
            .stat:nth-child(2) {border:0;}
        }
        @media (max-width: 620px) {
            .block-container {padding:0 .8rem 2rem;}
            .st-key-brandbar {padding:10px 12px;}
            .brand-name {min-width:100%;} .hero {grid-template-columns:1fr; height:auto; padding:25px 20px;}
            .hero-visual {height:205px;} .hero p {font-size:16px;}
            .hero-actions {flex-wrap:wrap;} .feature-grid {grid-template-columns:1fr;}
            .stats-strip {grid-template-columns:1fr;} .stat {border:0; border-bottom:1px solid #ffffff44;}
            .cookie-copy {font-size:11px;} .st-key-cookie_banner {padding:12px;}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def access_logo() -> str:
    return """
    <div class="brand-name">
      <svg viewBox="0 0 48 44" aria-hidden="true">
        <path d="M24 2 47 42H34L24 24 14 42H1L24 2Z" fill="white"/>
        <path d="M20 31h9l5 11H14l6-11Z" fill="#a0004c"/>
      </svg>
      <span>ACCESS BANK</span>
    </div>
    """


def hero_art() -> str:
    return """
    <div class="hero-visual" role="img" aria-label="Churn analytics dashboard illustration">
      <div class="device">
        <div class="device-screen">
          <div class="screen-heading">CUSTOMER ACTIVITY</div>
          <div class="screen-users">♟ ♟</div>
          <div class="chart-bars">
            <i style="height:34%"></i><i style="height:48%"></i><i style="height:60%"></i>
            <i style="height:77%"></i><i style="height:92%"></i>
          </div>
        </div>
        <div class="device-base"></div>
      </div>
      <div class="risk-card"><small>Churn Risk</small><b>72%</b><div class="risk-meter"><i></i></div></div>
    </div>
    """


def feature_cards() -> str:
    items = [
        ("people", "Customer Prediction", "Predict whether a customer will churn or stay."),
        ("bars", "Customer Insights", "Explore key factors influencing churn."),
        ("network", "ANN Model", "Powered by an Artificial Neural Network (ANN)."),
        ("shield", "Retention Support", "Identify at-risk customers and take timely action."),
    ]
    cards = []
    for icon, title, copy in items:
        symbols = {"people": "♙", "bars": "▥", "network": "⌘", "shield": "✓"}
        cards.append(
            f'<div class="feature-card"><div class="feature-icon"><span>{symbols[icon]}</span></div>'
            f'<div><b>{title}</b><small>{copy}</small></div></div>'
        )
    return f'<div class="feature-grid">{"".join(cards)}</div>'


def stats_strip() -> str:
    return """
    <div class="stats-strip">
      <div class="stat"><span class="stat-icon">♙</span><div><strong>10,000+</strong><span>Customers Analyzed</span></div></div>
      <div class="stat"><span class="stat-icon">▦</span><div><strong>ANN Model</strong><span>High-Accuracy Prediction</span></div></div>
      <div class="stat"><span class="stat-icon">◎</span><div><strong>Churn Risk Scoring</strong><span>For Proactive Retention</span></div></div>
      <div class="stat"><span class="stat-icon">↗</span><div><strong>Data-Driven Decisions</strong><span>Improve Customer Loyalty</span></div></div>
    </div>
    """


def show_navigation() -> None:
    page = st.session_state.get("page", "Home")
    nav_items = [
        ("Home", "nav_home"),
        ("Predict Churn", "nav_predict"),
        ("Customer Insights", "nav_insights"),
        ("Model Performance", "nav_performance"),
        ("About", "nav_about"),
    ]
    st.markdown('<a class="skip-link" href="#main-content">Skip to main content&nbsp; →</a>', unsafe_allow_html=True)
    with st.container(key="brandbar"):
        columns = st.columns([1.25, 0.62, 0.85, 1.05, 1.2, 0.6, 0.48, 0.3], gap="small")
        with columns[0]:
            st.markdown(access_logo(), unsafe_allow_html=True)
        for index, (label, key) in enumerate(nav_items, start=1):
            with columns[index]:
                if st.button(
                    label,
                    key=key,
                    type="primary" if page == label else "secondary",
                    use_container_width=True,
                ):
                    if "page" in st.query_params:
                        del st.query_params["page"]
                    st.session_state.page = label
                    st.rerun()
        with columns[6]:
            if st.button("ⓘ Help", key="nav_help", use_container_width=True):
                if "page" in st.query_params:
                    del st.query_params["page"]
                st.session_state.page = "About"
                st.rerun()
        with columns[7]:
            st.button("♙", key="nav_profile", help="Access Bank churn dashboard")


def load_resources():
    required = [MODEL_PATH, PREPROCESSOR_PATH, BOUNDS_PATH, METADATA_PATH]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts: {', '.join(missing)}. "
            "Run `python generate_artifacts.py` in the project folder first."
        )
    model = keras.models.load_model(MODEL_PATH, compile=False)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    outlier_bounds = joblib.load(BOUNDS_PATH)
    metadata = joblib.load(METADATA_PATH)
    return model, preprocessor, outlier_bounds, metadata


@st.cache_resource
def cached_resources():
    return load_resources()


def prepare_input(values: dict, outlier_bounds: dict) -> pd.DataFrame:
    frame = pd.DataFrame([values])
    for column, bounds in outlier_bounds.items():
        frame[column] = frame[column].clip(bounds["lower"], bounds["upper"])
    return frame


def render_home() -> None:
    st.html(
        f"""
        <main id="main-content">
          <section class="hero">
            <div class="hero-copy">
              <h1><em>Customer</em> Churn Prediction</h1>
              <p>Access Bank's AI-powered platform to identify customers at risk of leaving and enable proactive retention.</p>
              <div class="hero-actions">
                <a class="hero-action primary" href="?page=Predict%20Churn">▶&nbsp; Predict Customer Churn</a>
                <a class="hero-action" href="?page=Customer%20Insights">▥&nbsp; View Customer Insights</a>
              </div>
            </div>
            {hero_art()}
          </section>
          {feature_cards()}
          {stats_strip()}
        </main>
        """
    )
    st.markdown(
        '<p style="text-align:center;color:#8b7b85;font-size:11px;margin:18px 0 6px">'
        "Illustrative decision-support tool · Predictions are estimates, not guarantees.</p>",
        unsafe_allow_html=True,
    )


def render_predict() -> None:
    st.markdown('<h1 class="section-title">Predict Customer Churn</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-subtitle">Enter customer details to estimate churn risk with the Low-Loss Tuner ANN.</p>',
        unsafe_allow_html=True,
    )
    model, preprocessor, outlier_bounds, metadata = cached_resources()
    threshold = float(metadata["prediction_threshold"])
    with st.form("customer_prediction"):
        first, second, third = st.columns(3)
        with first:
            credit_score = st.number_input("Credit score", 300, 850, 650)
            geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
            gender = st.selectbox("Gender", ["Female", "Male"])
            age = st.number_input("Age", 18, 100, 35)
        with second:
            tenure = st.number_input("Tenure (years)", 0, 10, 5)
            balance = st.number_input("Account balance", min_value=0.0, value=60000.0, step=1000.0)
            products = st.selectbox("Number of products", [1, 2, 3, 4], index=0)
        with third:
            has_card = st.selectbox("Has credit card", ["Yes", "No"])
            active = st.selectbox("Active member", ["Yes", "No"])
            salary = st.number_input("Estimated annual salary", min_value=0.0, value=100000.0, step=1000.0)
        submitted = st.form_submit_button("Calculate churn risk", type="primary", use_container_width=True)

    if submitted:
        values = {
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": products,
            "HasCrCard": int(has_card == "Yes"),
            "IsActiveMember": int(active == "Yes"),
            "EstimatedSalary": salary,
        }
        transformed = preprocessor.transform(prepare_input(values, outlier_bounds))
        probability = float(model.predict(transformed, verbose=0).reshape(-1)[0])
        is_at_risk = probability >= threshold
        with st.container(border=True):
            left, right = st.columns([1, 2])
            with left:
                st.metric("Estimated churn risk", f"{probability:.1%}")
            with right:
                label = "Higher risk" if is_at_risk else "Lower risk"
                st.markdown(
                    f'<span class="risk-pill">{label}</span>'
                    f'<p style="margin-top:12px">At the model threshold of {threshold:.0%}, this customer is '
                    f'{"flagged for a retention review" if is_at_risk else "not flagged as likely to churn"}.</p>'
                    '<small>This is a model estimate; use it alongside customer context and human review.</small>',
                    unsafe_allow_html=True,
                )


def load_customer_data() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH.name}")
    return pd.read_csv(DATA_PATH)


def render_insights() -> None:
    customers = load_customer_data()
    st.markdown('<h1 class="section-title">Customer Insights</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-subtitle">Explore the churn patterns in the 10,000-customer training dataset.</p>',
        unsafe_allow_html=True,
    )
    total = len(customers)
    churned = int(customers["Exited"].sum())
    metrics = st.columns(4)
    metrics[0].metric("Customers analyzed", f"{total:,}")
    metrics[1].metric("Customers churned", f"{churned:,}")
    metrics[2].metric("Observed churn rate", f"{churned / total:.1%}")
    metrics[3].metric("Active members", f"{int(customers['IsActiveMember'].sum()):,}")
    left, right = st.columns(2)
    with left:
        st.subheader("Churn rate by geography")
        by_country = customers.groupby("Geography")["Exited"].mean().sort_values(ascending=False)
        st.bar_chart(by_country, y_label="Churn rate", color="#b00050")
    with right:
        st.subheader("Churn by activity status")
        activity = customers.groupby("IsActiveMember")["Exited"].mean()
        activity.index = ["Inactive", "Active"]
        st.bar_chart(activity, y_label="Churn rate", color="#d34b91")
    st.caption("Insights are descriptive statistics from the supplied dataset, not causal findings.")


def render_performance() -> None:
    st.markdown('<h1 class="section-title">Model Performance</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-subtitle">Held-out test results recorded in the training notebook.</p>',
        unsafe_allow_html=True,
    )
    metric_cols = st.columns(3)
    metric_cols[0].metric("Test accuracy", "86.20%")
    metric_cols[1].metric("Test ROC-AUC", "0.8572")
    metric_cols[2].metric("Test loss", "0.3388")
    comparison = pd.DataFrame(
        {
            "Test accuracy": [0.862, 0.773, 0.7705, 0.7595],
        },
        index=[
            "Low-Loss Tuner ANN",
            "KerasTuner-Tuned ANN",
            "ANN with Dropout + Early Stopping",
            "Baseline ANN",
        ],
    )
    st.subheader("Test accuracy by model")
    st.bar_chart(comparison, color="#b00050", x_label="Model", y_label="Accuracy")
    st.subheader("Low-Loss Tuner ANN · confusion matrix")
    matrix = pd.DataFrame(
        [[1542, 51], [225, 182]],
        index=["Actual stay", "Actual churn"],
        columns=["Predicted stay", "Predicted churn"],
    )
    st.dataframe(matrix, use_container_width=True)
    st.caption(
        "At a 0.50 threshold the model identified 182 of 407 churners (45% recall). "
        "Accuracy alone should not be used to prioritize customer outreach."
    )


def render_about() -> None:
    st.html(
        """
        <main>
        <h1 class="section-title">About this dashboard</h1>
        <p class="section-subtitle">A customer-retention decision-support prototype for Access Bank.</p>
        <div class="result-card">
          <h3 style="color:#a0004c;margin-top:0">Low-Loss Tuner ANN</h3>
          <p>The prediction model was selected from the supplied notebook's comparison by held-out test accuracy.
          It uses customer account and engagement features to estimate the probability of churn.</p>
          <p><b>Responsible use:</b> the prediction is an estimate, not a decision or a guarantee. Review customer
          context before taking action. The training dataset is historical and may not represent current customers.</p>
          <p>This prototype does not connect to Access Bank systems or send customer data anywhere.</p>
        </div>
        </main>
        """,
    )


def render_cookie_banner() -> None:
    if st.session_state.get("cookie_consent"):
        return
    with st.container(key="cookie_banner"):
        st.markdown('<p class="cookie-title">About Cookies on Access Bank Website</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="cookie-copy">This website stores cookies on your computer or device. These cookies are used to enhance your browsing experience, '
            'for analytics on how our website is used, and to assist in our marketing and promotional efforts.</p>',
            unsafe_allow_html=True,
        )
        buttons = st.columns([1, 1, 1.25, 1.1])
        if buttons[0].button("Accept All", key="cookie_accept", type="primary", use_container_width=True):
            st.session_state.cookie_consent = "all"
            st.rerun()
        if buttons[1].button("Allow Only Necessary", key="cookie_necessary", use_container_width=True):
            st.session_state.cookie_consent = "necessary"
            st.rerun()
        if buttons[2].button("More Settings", key="cookie_settings", use_container_width=True):
            st.session_state.show_cookie_settings = not st.session_state.get("show_cookie_settings", False)
        if st.session_state.get("show_cookie_settings"):
            st.caption("Only essential session preferences are used in this prototype.")


def main() -> None:
    add_styles()
    query_page = st.query_params.get("page")
    if query_page in {"Home", "Predict Churn", "Customer Insights", "Model Performance", "About"}:
        st.session_state.page = query_page
    current_page = st.session_state.get("page", "Home")
    show_navigation()
    if current_page == "Home":
        render_home()
    if current_page == "Predict Churn":
        render_predict()
    elif current_page == "Customer Insights":
        render_insights()
    elif current_page == "Model Performance":
        render_performance()
    elif current_page == "About":
        render_about()
    render_cookie_banner()


main()
