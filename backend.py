import pandas as pd
import numpy as np
import joblib
import warnings

# Suppress sklearn version warnings between Colab and Streamlit
warnings.filterwarnings('ignore', category=UserWarning)

# 1. Pre-load assets
try:
    agents_stats_df = pd.read_csv('agents_pick_rates.csv')
    agents_stats_df['Pick_Rate_Num'] = agents_stats_df['Pick Rate'].astype(str).str.rstrip('%').astype(float) / 100.0
    scaler = joblib.load('scaler.pkl')
except Exception as e:
    agents_stats_df = None
    scaler = None

def load_all_models():
    """Loads all trained model pkl files into a dictionary."""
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
            
    return loaded_models

def get_team_meta_score(map_name: str, team_agents: list) -> float:
    """Calculates the raw historical pick rate for drafted agents."""
    if agents_stats_df is None: return 0.50
    sub_stats = agents_stats_df[agents_stats_df['Map'] == map_name]
    if sub_stats.empty: sub_stats = agents_stats_df 
    pick_rates = sub_stats[sub_stats['Agent'].isin(team_agents)]['Pick_Rate_Num']
    return pick_rates.mean() if not pick_rates.empty else 0.0

def build_model_input(selected_map: str, team_a_agents: list, team_b_agents: list, expected_features: list) -> pd.DataFrame:
    """Transforms inputs, applies scaling, and structures the 30-feature array."""
    input_dict = {feature: 0.0 for feature in expected_features}
    
    # Categorical Encoding
    if f"Map_{selected_map}" in input_dict: input_dict[f"Map_{selected_map}"] = 1.0
    for agent in team_a_agents:
        if f"Team_A_has_{agent}" in input_dict: input_dict[f"Team_A_has_{agent}"] = 1.0
    for agent in team_b_agents:
        if f"Team_B_has_{agent}" in input_dict: input_dict[f"Team_B_has_{agent}"] = 1.0
        
    # Raw Meta Score Calculations
    team_a_meta = get_team_meta_score(selected_map, team_a_agents)
    team_b_meta = get_team_meta_score(selected_map, team_b_agents)
    meta_diff = team_a_meta - team_b_meta
    
    # Apply Standard Scaler
    if scaler:
        raw_numeric = np.array([[0.5, 0.5, team_a_meta, team_b_meta, meta_diff]])
        scaled_numeric = scaler.transform(raw_numeric)[0]
        team_a_meta_scaled = scaled_numeric[2]
        team_b_meta_scaled = scaled_numeric[3]
        meta_diff_scaled = scaled_numeric[4]
    else:
        team_a_meta_scaled, team_b_meta_scaled, meta_diff_scaled = team_a_meta, team_b_meta, meta_diff
        
    # Slot scaled features into the dictionary
    if 'Team_A_Meta_Score' in input_dict: input_dict['Team_A_Meta_Score'] = team_a_meta_scaled
    if 'Team_B_Meta_Score' in input_dict: input_dict['Team_B_Meta_Score'] = team_b_meta_scaled
    if 'Meta_Score_Diff' in input_dict: input_dict['Meta_Score_Diff'] = meta_diff_scaled
    
    return pd.DataFrame([input_dict], columns=expected_features)

def predict_match_outcome(model, input_df: pd.DataFrame) -> tuple:
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    return prediction, probability

def predict_all_models(models_dict: dict, input_df: pd.DataFrame) -> list:
    """Generates predictions across all loaded models for comparison."""
    results = []
    for name, model in models_dict.items():
        pred_class, prob = predict_match_outcome(model, input_df)
        results.append({
            "Model": name,
            "Team A Win Prob (%)": f"{prob * 100:.2f}%",
            "Predicted Winner": "Team A" if pred_class == 1 else "Team B"
        })
    return results
