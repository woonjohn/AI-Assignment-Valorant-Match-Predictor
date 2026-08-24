import streamlit as st
import pandas as pd
from backend import build_model_input, predict_match_outcome, load_all_models, predict_all_models

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Valorant Tactical Predictor",
    page_icon="🎮",
    layout="wide",
)

# ============================================================
# 2. RESOURCE LOADING (Cached)
# ============================================================
@st.cache_resource
def get_models():
    return load_all_models()

models_dict = get_models()

if not models_dict:
    st.error("No model files found. Ensure `.pkl` files are in the repository root directory.")
    st.stop()

# Extract expected features from the first available model
first_model = list(models_dict.values())[0]
EXPECTED_FEATURES = getattr(first_model, 'feature_names_in_', None)

if EXPECTED_FEATURES is None:
    # Backup feature list matching the 30 selected features
    EXPECTED_FEATURES = [
        'Map_Split', 'Team_A_has_chamber', 'Team_A_has_kayo', 'Team_A_has_phoenix', 'Team_A_has_sova',
        'Team_A_has_waylay', 'Team_B_has_breach', 'Team_B_has_brimstone', 'Team_B_has_chamber', 'Team_B_has_deadlock',
        'Team_B_has_fade', 'Team_B_has_gekko', 'Team_B_has_harbor', 'Team_B_has_iso', 'Team_B_has_jett',
        'Team_B_has_kayo', 'Team_B_has_killjoy', 'Team_B_has_phoenix', 'Team_B_has_raze', 'Team_B_has_reyna',
        'Team_B_has_sage', 'Team_B_has_skye', 'Team_B_has_sova', 'Team_B_has_tejo', 'Team_B_has_veto',
        'Team_B_has_vyse', 'Team_B_has_waylay', 'Team_A_Meta_Score', 'Team_B_Meta_Score', 'Meta_Score_Diff'
    ]

# ============================================================
# 3. SIDEBAR & SESSION STATE
# ============================================================
st.sidebar.header("⚙️ Model Settings")
selected_model_name = st.sidebar.selectbox(
    "Active Prediction Engine:",
    list(models_dict.keys())
)
active_model = models_dict[selected_model_name]

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

# ============================================================
# 4. MAIN UI HEADER
# ============================================================
st.title("🎮 Valorant Pre-Match Tactical Predictor")
st.markdown("Select the map and drafted agents to forecast the win probability.")
st.info(f"Current Selected Model: **{selected_model_name}**")
st.divider()

# ============================================================
# 5. DRAFT INPUT LAYOUT
# ============================================================
MAPS = ['Abyss', 'Ascent', 'Bind', 'Breeze', 'Corrode', 'Fracture', 'Haven', 'Lotus', 'Pearl', 'Split']
AGENTS = ['astra', 'breach', 'brimstone', 'chamber', 'clove', 'cypher', 'deadlock', 'fade', 'gekko', 'harbor', 'iso', 'jett', 'kayo', 'killjoy', 'miks', 'neon', 'omen', 'phoenix', 'raze', 'reyna', 'sage', 'skye', 'sova', 'tejo', 'veto', 'viper', 'vyse', 'waylay', 'yoru']

col_left, col_mid, col_right = st.columns([1, 1, 1])

with col_left:
    st.subheader("Team A Draft")
    team_a = [st.selectbox(f"Agent {i+1}", AGENTS, key=f"a_{i}") for i in range(5)]

with col_right:
    st.subheader("Team B Draft")
    team_b = [st.selectbox(f"Agent {i+1}", AGENTS, key=f"b_{i}") for i in range(5)]

with col_mid:
    st.subheader("Match Setup")
    selected_map = st.selectbox("Select Map", MAPS)
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    if st.button("Generate Prediction", type="primary", use_container_width=True):
        input_df = build_model_input(selected_map, team_a, team_b, EXPECTED_FEATURES)
        pred_class, probability = predict_match_outcome(active_model, input_df)
        all_comparison_results = predict_all_models(models_dict, input_df)
        
        st.session_state.prediction_result = {
            "class": pred_class,
            "probability": probability,
            "team_a": team_a,
            "team_b": team_b,
            "map": selected_map,
            "all_results": all_comparison_results
        }

# ============================================================
# 6. RESULT TABS
# ============================================================
st.divider()
prediction_tab, comparison_tab = st.tabs(["Prediction Outcome", "Multi-Model Comparison"])

res = st.session_state.prediction_result

with prediction_tab:
    if res is None:
        st.caption("Awaiting draft inputs. Click 'Generate Prediction' to view outcomes.")
    else:
        prob_pct = res['probability'] * 100
        if res['class'] == 1:
            st.success(f"**Advantage: Team A** (Win Probability: {prob_pct:.1f}%)")
        else:
            st.warning(f"**Advantage: Team B** (Team A Win Probability: {prob_pct:.1f}%)")
            
        st.progress(float(res['probability']))

with comparison_tab:
    if res is None:
        st.caption("Generate a prediction to see how all models evaluate this draft.")
    else:
        st.markdown("### Cross-Paradigm Model Comparison")
        st.markdown("Below is the side-by-side output from all 4 trained algorithmic paradigms for the current draft:")
        st.dataframe(pd.DataFrame(res['all_results']), use_container_width=True)
