import streamlit as st
import pandas as pd
import numpy as np
import joblib
import warnings

# Suppress sklearn version warnings between Colab and Streamlit
warnings.filterwarnings('ignore', category=UserWarning)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Valorant Tactical Predictor",
    page_icon="🎮",
    layout="wide",
)

# ============================================================
# 2. BACKEND ENGINE & RESOURCE LOADING
# ============================================================
@st.cache_resource
def load_assets():
    """Loads CSV stats, scaler, and all trained models safely."""
    # Pre-load agent stats
    try:
        agents_stats_df = pd.read_csv('agents_pick_rates.csv')
        agents_stats_df['Pick_Rate_Num'] = agents_stats_df['Pick Rate'].astype(str).str.rstrip('%').astype(float) / 100.0
    except Exception:
        agents_stats_df = None

    # Pre-load scaler
    try:
        scaler = joblib.load('scaler.pkl')
    except Exception:
        scaler = None

    # Pre-load all models
    model_files = {
        "XGBoost (Boosting Ensemble)": "xgboost_tuned_model.pkl",
        "Random Forest (Bagging Ensemble)": "random_forest_model.pkl",
        "Artificial Neural Network (ANN)": "ann_model.pkl",
        "Logistic Regression (Linear Baseline)": "logistic_regression_model.pkl"
    }
    
    loaded_models = {}
    for name, file_path in model_files.items():
        try:
            loaded_models[name] = joblib.load(file_path)
        except Exception:
            pass
            
    return agents_stats_df, scaler, loaded_models

agents_stats_df, scaler, models_dict = load_assets()

if not models_dict:
    st.error("No model files found. Ensure your `.pkl` files are in the repository root directory.")
    st.stop()

# Extract expected features from the first available model
first_model = list(models_dict.values())[0]
EXPECTED_FEATURES = getattr(first_model, 'feature_names_in_', None)

if EXPECTED_FEATURES is None:
    EXPECTED_FEATURES = [
        'Map_Split', 'Team_A_has_chamber', 'Team_A_has_kayo', 'Team_A_has_phoenix', 'Team_A_has_sova',
        'Team_A_has_waylay', 'Team_B_has_breach', 'Team_B_has_brimstone', 'Team_B_has_chamber', 'Team_B_has_deadlock',
        'Team_B_has_fade', 'Team_B_has_gekko', 'Team_B_has_harbor', 'Team_B_has_iso', 'Team_B_has_jett',
        'Team_B_has_kayo', 'Team_B_has_killjoy', 'Team_B_has_phoenix', 'Team_B_has_raze', 'Team_B_has_reyna',
        'Team_B_has_sage', 'Team_B_has_skye', 'Team_B_has_sova', 'Team_B_has_tejo', 'Team_B_has_veto',
        'Team_B_has_vyse', 'Team_B_has_waylay', 'Team_A_Meta_Score', 'Team_B_Meta_Score', 'Meta_Score_Diff'
    ]

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================
def get_team_meta_score(map_name: str, team_agents: list) -> float:
    if agents_stats_df is None: return 0.50
    sub_stats = agents_stats_df[agents_stats_df['Map'] == map_name]
    if sub_stats.empty: sub_stats = agents_stats_df 
    pick_rates = sub_stats[sub_stats['Agent'].isin(team_agents)]['Pick_Rate_Num']
    return pick_rates.mean() if not pick_rates.empty else 0.0

def build_model_input(selected_map: str, team_a_agents: list, team_b_agents: list, expected_features: list) -> pd.DataFrame:
    input_dict = {feature: 0.0 for feature in expected_features}
    
    if f"Map_{selected_map}" in input_dict: input_dict[f"Map_{selected_map}"] = 1.0
    for agent in team_a_agents:
        if f"Team_A_has_{agent}" in input_dict: input_dict[f"Team_A_has_{agent}"] = 1.0
    for agent in team_b_agents:
        if f"Team_B_has_{agent}" in input_dict: input_dict[f"Team_B_has_{agent}"] = 1.0
        
    team_a_meta = get_team_meta_score(selected_map, team_a_agents)
    team_b_meta = get_team_meta_score(selected_map, team_b_agents)
    meta_diff = team_a_meta - team_b_meta
    
    if scaler:
        raw_numeric = np.array([[0.5, 0.5, team_a_meta, team_b_meta, meta_diff]])
        scaled_numeric = scaler.transform(raw_numeric)[0]
        team_a_meta_scaled = scaled_numeric[2]
        team_b_meta_scaled = scaled_numeric[3]
        meta_diff_scaled = scaled_numeric[4]
    else:
        team_a_meta_scaled, team_b_meta_scaled, meta_diff_scaled = team_a_meta, team_b_meta, meta_diff
        
    if 'Team_A_Meta_Score' in input_dict: input_dict['Team_A_Meta_Score'] = team_a_meta_scaled
    if 'Team_B_Meta_Score' in input_dict: input_dict['Team_B_Meta_Score'] = team_b_meta_scaled
    if 'Meta_Score_Diff' in input_dict: input_dict['Meta_Score_Diff'] = meta_diff_scaled
    
    return pd.DataFrame([input_dict], columns=expected_features)

def predict_match_outcome(model, input_df: pd.DataFrame) -> tuple:
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    return prediction, probability

def predict_all_models(models_dict: dict, input_df: pd.DataFrame) -> list:
    results = []
    for name, model in models_dict.items():
        pred_class, prob = predict_match_outcome(model, input_df)
        results.append({
            "Model": name,
            "Team A Win Prob (%)": f"{prob * 100:.2f}%",
            "Predicted Winner": "Team A" if pred_class == 1 else "Team B"
        })
    return results

# ============================================================
# 4. SIDEBAR & SESSION STATE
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
# 5. MAIN UI HEADER
# ============================================================
st.title("🎮 Valorant Pre-Match Tactical Predictor")
st.markdown("Select the map and drafted agents to forecast the win probability.")
st.info(f"Current Selected Model: **{selected_model_name}**")
st.divider()

# ============================================================
# 6. DRAFT INPUT LAYOUT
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
# 7. RESULT TABS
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
