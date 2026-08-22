import streamlit as st
import pandas as pd
import joblib
from backend import build_model_input, predict_match_outcome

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
def load_model(model_path: str):
    return joblib.load(model_path)

# Load the serialized XGBoost model (Update path if necessary for GitHub deployment)
try:
    model = load_model("xgboost_tuned_model.pkl")
    # Dynamically extract the 30 features the model expects
    EXPECTED_FEATURES = model.feature_names_in_ 
except Exception as e:
    st.error("Model file not found. Ensure 'xgboost_tuned_model.pkl' is in the repository.")
    st.stop()

# ============================================================
# 3. SESSION STATE
# ============================================================
if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

# ============================================================
# 4. MAIN UI HEADER
# ============================================================
st.title("🎮 Valorant Pre-Match Tactical Predictor")
st.markdown("Select the map and drafted agents to forecast the win probability.")
st.info("Current Backend: **Tuned XGBoost (Ensemble)**")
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
        # Transform inputs and run inference
        input_df = build_model_input(selected_map, team_a, team_b, EXPECTED_FEATURES)
        pred_class, probability = predict_match_outcome(model, input_df)
        
        # Save to session state to persist across tabs
        st.session_state.prediction_result = {
            "class": pred_class,
            "probability": probability,
            "team_a": team_a,
            "team_b": team_b,
            "map": selected_map
        }

# ============================================================
# 6. RESULT TABS
# ============================================================
st.divider()
prediction_tab, model_tab = st.tabs(["Prediction Outcome", "Model Diagnostics"])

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

with model_tab:
    st.markdown("### Model Information")
    st.write(f"**Algorithm:** XGBoost Classifier")
    st.write(f"**Max Depth:** 3 | **Estimators:** 100 | **Learning Rate:** 0.1")
    st.caption("Note: This model evaluates pre-match draft composition. Real-time tactical execution and player mechanics are not factored into this probability.")
