from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_models():
    return (
        joblib.load(MODEL_DIR / "rating_regression_model.pkl"),
        joblib.load(MODEL_DIR / "visit_mode_classification_model.pkl"),
        joblib.load(MODEL_DIR / "attraction_recommendation_model.pkl"),
    )


@st.cache_data
def load_data():
    return (
        pd.read_csv(DATA_DIR / "master_dataset.csv"),
        pd.read_csv(DATA_DIR / "attraction_info.csv"),
    )


required_files = [
    MODEL_DIR / "rating_regression_model.pkl",
    MODEL_DIR / "visit_mode_classification_model.pkl",
    MODEL_DIR / "attraction_recommendation_model.pkl",
    DATA_DIR / "master_dataset.csv",
    DATA_DIR / "attraction_info.csv",
]
missing_files = [path.relative_to(BASE_DIR) for path in required_files if not path.is_file()]
if missing_files:
    st.error(
        "The application is missing required project files: "
        + ", ".join(str(path) for path in missing_files)
    )
    st.stop()

regression_model, classification_model, recommendation_model = load_models()
df, attraction_info = load_data()
item_similarity_df = recommendation_model["similarity_matrix"]


st.markdown(
    """
    <style>
    :root {
        --ink: #142a36;
        --muted: #647783;
        --teal: #087e83;
        --mint: #dff3ee;
        --paper: #f4f8f6;
        --line: #dce8e4;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 90% 0%, rgba(181, 226, 213, .32), transparent 34%),
            var(--paper);
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: #102b38;
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #edf7f4; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a { color: #91e0ca; }
    .hero {
        padding: 2rem 2.2rem;
        border-radius: 22px;
        color: #f6fffc;
        background: linear-gradient(118deg, #102d3a 0%, #14515a 62%, #087e83 100%);
        box-shadow: 0 16px 38px rgba(16, 45, 58, .16);
        margin: .4rem 0 1.4rem;
    }
    .hero-kicker {
        color: #a9e7d5;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .15em;
        text-transform: uppercase;
        margin-bottom: .45rem;
    }
    .hero h1 {
        color: #fff;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.08;
        margin: 0;
        letter-spacing: -.04em;
    }
    .hero p {
        color: #d4e9e4;
        font-size: 1.02rem;
        max-width: 760px;
        margin: .8rem 0 0;
    }
    .metric-card {
        background: rgba(255,255,255,.86);
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1rem 1.15rem;
        min-height: 92px;
        box-shadow: 0 7px 22px rgba(26, 60, 67, .045);
    }
    .metric-label {
        color: var(--muted);
        font-size: .78rem;
        font-weight: 650;
        letter-spacing: .04em;
        text-transform: uppercase;
    }
    .metric-value {
        color: var(--ink);
        font-size: 1.65rem;
        font-weight: 750;
        margin-top: .22rem;
    }
    .section-intro { color: var(--muted); margin: -.35rem 0 1.2rem; }
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        color: #263b45 !important;
        opacity: 1 !important;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        border-radius: 10px 10px 0 0;
        color: #425964 !important;
        font-weight: 650;
        opacity: 1 !important;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--teal);
        border-bottom-color: var(--teal);
    }
    .stButton > button[kind="primary"] {
        background: var(--teal);
        border: 1px solid var(--teal);
        border-radius: 10px;
        font-weight: 650;
        min-height: 2.75rem;
    }
    .stButton > button[kind="primary"]:hover {
        background: #06676b;
        border-color: #06676b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_options(column):
    return sorted(df[column].dropna().astype(int).unique().tolist())


attraction_ids = sorted(
    attraction_info["AttractionId"].dropna().astype(int).unique()
)
attraction_names = attraction_info.set_index("AttractionId")["Attraction"].to_dict()
mode_lookup = (
    df.dropna(subset=["VisitMode"])
    .drop_duplicates("VisitMode")
    .set_index("VisitMode")["VisitModeName"]
    .to_dict()
)
type_lookup = (
    df.dropna(subset=["AttractionTypeId", "AttractionType"])
    .drop_duplicates("AttractionTypeId")
    .set_index("AttractionTypeId")["AttractionType"]
    .to_dict()
)

year_options = get_options("VisitYear")
month_options = get_options("VisitMonth")
mode_options = get_options("VisitMode")
type_options = get_options("AttractionTypeId")
continent_options = get_options("ContinentId")
region_options = get_options("RegionId")
country_options = get_options("CountryId")


st.sidebar.markdown("## 🌍 Travel Insights")
st.sidebar.caption("Tourism Experience Analytics")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "Explore tourism patterns, estimate visitor ratings, predict visit modes, "
    "and discover attractions with similar visitor preferences."
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Project author**  \nAnkit Kumar Sharma")
st.sidebar.markdown(
    "[View project on GitHub](https://github.com/Ankit-604/Tourism-Experience-Analytics)"
)
st.sidebar.caption("Models are estimates based on historical project data.")


st.markdown(
    """
    <section class="hero">
        <div class="hero-kicker">Tourism · Data · Discovery</div>
        <h1>Make every trip<br>more meaningful.</h1>
        <p>Explore visitor behaviour and use machine learning to find the right
        experiences, understand travel intent, and estimate attraction ratings.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

metric_columns = st.columns(4)
metrics = [
    ("Visitor reviews", f"{len(df):,}"),
    ("Unique travellers", f"{df['UserId'].nunique():,}"),
    ("Attractions", f"{attraction_info['AttractionId'].nunique():,}"),
    ("Average rating", f"{df['Rating'].mean():.2f} / 5"),
]
for column, (label, value) in zip(metric_columns, metrics):
    with column:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
st.markdown("### Choose a travel insight")
st.markdown(
    '<p class="section-intro">Select a tool below to get started.</p>',
    unsafe_allow_html=True,
)

tab_rating, tab_mode, tab_recommend = st.tabs(
    ["⭐  Rating forecast", "🧭  Visit mode", "📍  Explore attractions"]
)


with tab_rating:
    st.subheader("Estimate an attraction rating")
    st.markdown(
        '<p class="section-intro">Choose a visit context to estimate the '
        'rating on a 1–5 scale.</p>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        left, right = st.columns(2)
        with left:
            reg_year = st.selectbox("Visit year", year_options, key="reg_year")
            reg_month = st.selectbox("Visit month", month_options, key="reg_month")
            reg_mode = st.selectbox(
                "Traveling as",
                mode_options,
                format_func=lambda value: mode_lookup.get(value, str(value)),
                key="reg_mode",
            )
            reg_attraction = st.selectbox(
                "Attraction",
                attraction_ids,
                format_func=lambda value: f"{attraction_names.get(value, 'Unknown')} · {value}",
                key="reg_attraction",
            )
        with right:
            reg_type = st.selectbox(
                "Attraction type",
                type_options,
                format_func=lambda value: type_lookup.get(value, f"Type {value}"),
                key="reg_type",
            )
            reg_continent = st.selectbox(
                "Continent ID", continent_options, key="reg_continent"
            )
            reg_region = st.selectbox("Region ID", region_options, key="reg_region")
            reg_country = st.selectbox(
                "Country ID", country_options, key="reg_country"
            )

        if st.button("Estimate rating", type="primary", key="predict_rating"):
            input_data = pd.DataFrame(
                [
                    {
                        "VisitYear": reg_year,
                        "VisitMonth": reg_month,
                        "VisitMode": reg_mode,
                        "AttractionId": reg_attraction,
                        "AttractionTypeId": reg_type,
                        "ContinentId": reg_continent,
                        "RegionId": reg_region,
                        "CountryId": reg_country,
                    }
                ]
            )
            for column in [
                "VisitMode",
                "AttractionId",
                "AttractionTypeId",
                "ContinentId",
                "RegionId",
                "CountryId",
            ]:
                input_data[column] = input_data[column].astype("category")
            prediction = float(regression_model.predict(input_data)[0])
            st.success(f"Estimated visitor rating: **{prediction:.2f} / 5**")
            st.caption("This is a model estimate, not a guaranteed visitor review.")


with tab_mode:
    st.subheader("Predict a likely visit mode")
    st.markdown(
        '<p class="section-intro">Use the trip date, destination profile, and '
        'attraction to estimate the likely travel group.</p>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        left, right = st.columns(2)
        with left:
            cls_year = st.selectbox("Visit year", year_options, key="cls_year")
            cls_month = st.selectbox("Visit month", month_options, key="cls_month")
            cls_attraction = st.selectbox(
                "Attraction",
                attraction_ids,
                format_func=lambda value: f"{attraction_names.get(value, 'Unknown')} · {value}",
                key="cls_attraction",
            )
            cls_type = st.selectbox(
                "Attraction type",
                type_options,
                format_func=lambda value: type_lookup.get(value, f"Type {value}"),
                key="cls_type",
            )
        with right:
            cls_continent = st.selectbox(
                "Continent ID", continent_options, key="cls_continent"
            )
            cls_region = st.selectbox("Region ID", region_options, key="cls_region")
            cls_country = st.selectbox(
                "Country ID", country_options, key="cls_country"
            )

        if st.button("Predict visit mode", type="primary", key="predict_mode"):
            input_data = pd.DataFrame(
                [
                    {
                        "VisitYear": cls_year,
                        "VisitMonth": cls_month,
                        "AttractionId": cls_attraction,
                        "AttractionTypeId": cls_type,
                        "ContinentId": cls_continent,
                        "RegionId": cls_region,
                        "CountryId": cls_country,
                    }
                ]
            )
            for column in [
                "AttractionId",
                "AttractionTypeId",
                "ContinentId",
                "RegionId",
                "CountryId",
            ]:
                input_data[column] = input_data[column].astype("category")

            prediction = classification_model.predict(input_data)[0]
            predicted_mode = mode_lookup.get(prediction, str(prediction))
            st.success(f"Most likely travel group: **{predicted_mode}**")

            if hasattr(classification_model, "predict_proba"):
                probabilities = classification_model.predict_proba(input_data)[0]
                probability_df = pd.DataFrame(
                    {
                        "Visit mode": [
                            mode_lookup.get(value, str(value))
                            for value in classification_model.classes_
                        ],
                        "Likelihood": probabilities,
                    }
                ).sort_values("Likelihood", ascending=False)
                st.caption("Model confidence by visit mode")
                st.bar_chart(
                    probability_df.set_index("Visit mode"),
                    y="Likelihood",
                    color="#087e83",
                )


with tab_recommend:
    st.subheader("Find similar attractions")
    st.markdown(
        '<p class="section-intro">Recommendations are based on similarities in '
        'historical visitor-rating patterns.</p>',
        unsafe_allow_html=True,
    )
    left, right = st.columns([3, 1])
    with left:
        selected_attraction = st.selectbox(
            "Start with an attraction",
            attraction_ids,
            format_func=lambda value: f"{attraction_names.get(value, 'Unknown')} · {value}",
            key="recommendation_attraction",
        )
    with right:
        top_n = st.slider("Show results", min_value=1, max_value=10, value=5)

    if st.button("Discover similar places", type="primary", key="get_recommendations"):
        if selected_attraction not in item_similarity_df.columns:
            st.error("The selected attraction is not available in the similarity model.")
        else:
            similar = (
                item_similarity_df[selected_attraction]
                .drop(index=selected_attraction, errors="ignore")
                .sort_values(ascending=False)
                .head(top_n)
                .rename("Similarity")
                .reset_index()
            )
            similar.columns = ["AttractionId", "Similarity"]
            recommendations = similar.merge(
                attraction_info, on="AttractionId", how="left"
            )
            recommendations["Similarity"] *= 100
            recommendations = recommendations[
                [
                    "Attraction",
                    "AttractionType",
                    "AverageRating",
                    "TotalRatings",
                    "Similarity",
                ]
            ].rename(
                columns={
                    "Attraction": "Recommended attraction",
                    "AttractionType": "Category",
                    "AverageRating": "Average rating",
                    "TotalRatings": "Reviews",
                    "Similarity": "Similarity",
                }
            )
            st.dataframe(
                recommendations.round(2),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Average rating": st.column_config.NumberColumn(
                        format="%.2f / 5"
                    ),
                    "Similarity": st.column_config.ProgressColumn(
                        min_value=0,
                        max_value=100,
                        format="%.1f%%",
                    ),
                },
            )
            st.caption(
                "Similarity reflects rating-pattern overlap and does not guarantee "
                "geographic or semantic similarity."
            )


st.markdown("---")
st.caption(
    "Tourism Experience Analytics · Ankit Kumar Sharma · "
    "[GitHub repository](https://github.com/Ankit-604/Tourism-Experience-Analytics)"
)
