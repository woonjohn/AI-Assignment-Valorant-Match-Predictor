from PIL import Image
from streamlit_image_select import image_select
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import os
import io
import random
import time
import warnings

# Suppress sklearn version warnings
warnings.filterwarnings('ignore', category=UserWarning)

import base64

def set_background(image_file):
    with open(image_file, "rb") as image:
        encoded_string = base64.b64encode(image.read()).decode()
    
    # CSS to inject the background and darken it slightly so text remains readable
    css = f"""
    <style>
    .stApp {{
        background-image: linear-gradient(rgba(15, 25, 35, 0.7), rgba(15, 25, 35, 0.7)), url(data:image/webp;base64,{encoded_string});
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# ============================================================
# INITIALIZE SESSION STATE (FIXED DEFAULT DRAFT)
# ============================================================
# Historically proven 2021-2023 Meta Drafts
default_team_a = ["jett", "omen", "sova", "killjoy", "kayo"]
default_team_b = ["raze", "astra", "fade", "cypher", "breach"]

for i in range(5):
    # Initialize Team A
    if f"a_slot_{i}" not in st.session_state:
        st.session_state[f"a_slot_{i}"] = default_team_a[i]
    
    # Initialize Team B
    if f"b_slot_{i}" not in st.session_state:
        st.session_state[f"b_slot_{i}"] = default_team_b[i]

# Set a standard default map (Protected against st.rerun garbage collection)
if "map_choice" in st.session_state:
    st.session_state["safe_map_choice"] = st.session_state["map_choice"]
elif "safe_map_choice" in st.session_state:
    st.session_state["map_choice"] = st.session_state["safe_map_choice"]
else:
    st.session_state["map_choice"] = "Ascent"
    st.session_state["safe_map_choice"] = "Ascent"

if 'page' not in st.session_state:
    st.session_state.page = 'home'

if st.session_state.page == 'home':
    set_background("assets/valorant_wallpaper.webp")
    
# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================
def get_cropped_icon(img_path):
    """Trims transparent borders so the icon fits tightly."""
    try:
        im = Image.open(img_path)
        bbox = im.getbbox()
        return im.crop(bbox) if bbox else im
    except Exception:
        return "🎮"

tight_icon = get_cropped_icon("assets/valorant_logo.png")

st.set_page_config(
    page_title="Valorant Tactical Predictor",
    page_icon=tight_icon,
    layout="wide",
)

# ============================================================
# 2. BACKEND ENGINE & RESOURCE LOADING (WITH FALLBACKS)
# ============================================================
@st.cache_resource
def load_assets():
    """Loads CSV stats, scaler, and all trained models safely."""
    # Pre-load agent stats
    try:
        agents_stats_df = pd.read_csv('agents_pick_rates.csv')
        agents_stats_df['Pick_Rate_Num'] = agents_stats_df['Pick Rate'].astype(str).str.rstrip('%').astype(float) / 100.0
    except Exception as e:
        agents_stats_df = None

    # Pre-load map stats
    try:
        maps_stats_df = pd.read_csv('maps_stats.csv')
        maps_stats_df['Attacker_Win_Pct'] = maps_stats_df['Attacker Side Win Percentage'].astype(str).str.rstrip('%').astype(float) / 100.0
        maps_stats_df['Defender_Win_Pct'] = maps_stats_df['Defender Side Win Percentage'].astype(str).str.rstrip('%').astype(float) / 100.0
    except Exception:
        maps_stats_df = None
    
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
            loaded_models[name] = None  # Explicitly store None if file is missing

    return agents_stats_df, maps_stats_df, scaler, loaded_models

agents_stats_df, maps_stats_df, scaler, models_dict = load_assets()

# Verify at least one model is operational
available_models = {k: v for k, v in models_dict.items() if v is not None}
if not available_models:
    st.error("⚠️ System Alert: No trained model artifacts (`.pkl`) were found in the repository root directory.")
    st.stop()

# Set feature schema
EXPECTED_FEATURES = [
    "Map_Abyss", "Map_Ascent", "Map_Bind", "Map_Breeze", "Map_Corrode", "Map_Fracture", "Map_Haven", "Map_Lotus", "Map_Pearl", "Map_Split",
    "Team_A_has_astra", "Team_A_has_breach", "Team_A_has_brimstone", "Team_A_has_chamber", "Team_A_has_clove", "Team_A_has_cypher",
    "Team_A_has_deadlock", "Team_A_has_fade", "Team_A_has_gekko", "Team_A_has_harbor", "Team_A_has_iso", "Team_A_has_jett",
    "Team_A_has_kayo", "Team_A_has_killjoy", "Team_A_has_miks", "Team_A_has_neon", "Team_A_has_omen", "Team_A_has_phoenix",
    "Team_A_has_raze", "Team_A_has_reyna", "Team_A_has_sage", "Team_A_has_skye", "Team_A_has_sova", "Team_A_has_tejo",
    "Team_A_has_veto", "Team_A_has_viper", "Team_A_has_vyse", "Team_A_has_waylay", "Team_A_has_yoru",
    "Team_B_has_astra", "Team_B_has_breach", "Team_B_has_brimstone", "Team_B_has_chamber", "Team_B_has_clove", "Team_B_has_cypher",
    "Team_B_has_deadlock", "Team_B_has_fade", "Team_B_has_gekko", "Team_B_has_harbor", "Team_B_has_iso", "Team_B_has_jett",
    "Team_B_has_kayo", "Team_B_has_killjoy", "Team_B_has_miks", "Team_B_has_neon", "Team_B_has_omen", "Team_B_has_phoenix",
    "Team_B_has_raze", "Team_B_has_reyna", "Team_B_has_sage", "Team_B_has_skye", "Team_B_has_sova", "Team_B_has_tejo",
    "Team_B_has_veto", "Team_B_has_viper", "Team_B_has_vyse", "Team_B_has_waylay", "Team_B_has_yoru",
    "Attacker_Win_Pct", "Defender_Win_Pct", "Team_A_Meta_Score", "Team_B_Meta_Score", "Meta_Score_Diff"
]

MAPS = ['Abyss', 'Ascent', 'Bind', 'Breeze', 'Corrode', 'Fracture', 'Haven', 'Lotus', 'Pearl', 'Split']
AGENTS = ['empty', 'astra', 'breach', 'brimstone', 'chamber', 'clove', 'cypher', 'deadlock', 'fade', 'gekko', 'harbor', 'iso', 'jett', 'kayo', 'killjoy', 'miks', 'neon', 'omen', 'phoenix', 'raze', 'reyna', 'sage', 'skye', 'sova', 'tejo', 'veto', 'viper', 'vyse', 'waylay', 'yoru']
# Agent Role Classifications
AGENT_ROLES = {
    'brimstone': 'Controller', 'viper': 'Controller', 'omen': 'Controller', 'astra': 'Controller', 'harbor': 'Controller', 'clove': 'Controller', 'miks': 'Controller',
    'killjoy': 'Sentinel', 'cypher': 'Sentinel', 'sage': 'Sentinel', 'chamber': 'Sentinel', 'deadlock': 'Sentinel', 'vyse': 'Sentinel', 'veto': 'Sentinel',
    'sova': 'Initiator', 'breach': 'Initiator', 'skye': 'Initiator', 'kayo': 'Initiator', 'fade': 'Initiator', 'gekko': 'Initiator', 'tejo': 'Initiator',
    'phoenix': 'Duelist', 'jett': 'Duelist', 'reyna': 'Duelist', 'raze': 'Duelist', 'yoru': 'Duelist', 'neon': 'Duelist', 'iso': 'Duelist', 'waylay': 'Duelist'
}
# ============================================================
# 3. HELPER & PREDICTION FUNCTIONS
# ============================================================

#CACHED LOADER: Loads and converts 29 images into memory once
@st.cache_resource
def load_cached_avatars():
    modal_images = []
    ui_images = []
    
    for agent in AGENTS:
        agent_path = f"assets/agents/{agent.capitalize()}_icon.webp"
        role_name = AGENT_ROLES.get(agent.lower(), 'unknown').lower()
        role_path = f"assets/roles/{role_name}.png" 
        
        try:
            if agent == 'empty':
                blank_img = Image.new('RGBA', (110, 110), (40, 42, 53, 255)) # Lighter dark box
                ui_images.append(blank_img)
                modal_images.append(blank_img.convert('RGB'))
                continue
                
            # Open original high-res webp
            img = Image.open(agent_path).convert("RGBA")
            
            # Stamp role icon
            if os.path.exists(role_path):
                role_img = Image.open(role_path).convert("RGBA")
                icon_size = int(img.width * 0.28)
                role_img = role_img.resize((icon_size, icon_size), Image.Resampling.LANCZOS)
                img.paste(role_img, (4, img.height - icon_size - 4), mask=role_img)
                
            # FLATTENED RGB FOR MODAL (Full Size)
            modal_bg = Image.new('RGBA', img.size, (25, 27, 34, 255))
            modal_bg.paste(img, (0, 0), mask=img)
            modal_images.append(modal_bg.convert('RGB'))
            
            # CRISP RESIZING FOR MAIN UI (110x110 for Retina display at 55px width)
            ui_img_resized = img.resize((110, 110), Image.Resampling.LANCZOS)
            ui_images.append(ui_img_resized)
            
        except Exception as e:
            # Added error printing to the console so it doesn't fail silently!
            print(f"Error loading {agent}: {e}")
            fallback = Image.new('RGB', (100, 100), color='gray')
            ui_images.append(fallback)
            modal_images.append(fallback)
            
    return modal_images, ui_images
    
def get_team_meta_score(map_name: str, team_agents: list) -> float:
    """Calculates team meta pick rate with safe fallback."""
    if agents_stats_df is None:
        return 0.50
    sub_stats = agents_stats_df[agents_stats_df['Map'] == map_name]
    if sub_stats.empty:
        sub_stats = agents_stats_df
    pick_rates = sub_stats[sub_stats['Agent'].isin(team_agents)]['Pick_Rate_Num']
    return float(pick_rates.mean()) if not pick_rates.empty else 0.50

def get_map_win_pct(map_name: str) -> tuple:
    """Returns (attacker_win_pct, defender_win_pct) for the given map."""
    if maps_stats_df is None:
        return 0.50, 0.50
    sub_stats = maps_stats_df[maps_stats_df['Map'] == map_name]
    if sub_stats.empty:
        return 0.50, 0.50
    # Mean is used in case the CSV has multiple rows (e.g., different stages) for the same map
    return float(sub_stats['Attacker_Win_Pct'].mean()), float(sub_stats['Defender_Win_Pct'].mean())

def build_model_input(selected_map: str, team_a_agents: list, team_b_agents: list, expected_features: list) -> pd.DataFrame:
    """Transforms inputs into the 73-feature vector with scaling."""
    input_dict = {feature: 0.0 for feature in expected_features}

    # 1. Map Encoding (Case-safe)
    map_feature = f"Map_{selected_map.capitalize()}"
    if map_feature in input_dict:
        input_dict[map_feature] = 1.0
        
    # 2. Agent Encoding (Case-safe)
    for agent in team_a_agents:
        if agent and agent != 'empty':
            agent_col = f"Team_A_has_{agent.lower()}"
            if agent_col in input_dict:
                input_dict[agent_col] = 1.0
                
    for agent in team_b_agents:
        if agent and agent != 'empty':
            agent_col = f"Team_B_has_{agent.lower()}"
            if agent_col in input_dict:
                input_dict[agent_col] = 1.0

    # 3. Numerical Feature Scaling
    atk_pct, def_pct = get_map_win_pct(selected_map)
    team_a_meta = get_team_meta_score(selected_map, team_a_agents)
    team_b_meta = get_team_meta_score(selected_map, team_b_agents)
    meta_diff = team_a_meta - team_b_meta

    if scaler is not None:
        try:
            # Pass the REAL map percentages into the scaler
            raw_numeric = np.array([[atk_pct, def_pct, team_a_meta, team_b_meta, meta_diff]])
            scaled_numeric = scaler.transform(raw_numeric)[0]
            
            input_dict['Attacker_Win_Pct'] = float(scaled_numeric[0])
            input_dict['Defender_Win_Pct'] = float(scaled_numeric[1])
            input_dict['Team_A_Meta_Score'] = float(scaled_numeric[2])
            input_dict['Team_B_Meta_Score'] = float(scaled_numeric[3])
            input_dict['Meta_Score_Diff'] = float(scaled_numeric[4])
        except Exception:
            # Fallback to unscaled real numbers
            input_dict['Attacker_Win_Pct'] = atk_pct
            input_dict['Defender_Win_Pct'] = def_pct
            input_dict['Team_A_Meta_Score'] = team_a_meta
            input_dict['Team_B_Meta_Score'] = team_b_meta
            input_dict['Meta_Score_Diff'] = meta_diff
    else:
        input_dict['Attacker_Win_Pct'] = 0.5
        input_dict['Defender_Win_Pct'] = 0.5
        input_dict['Team_A_Meta_Score'] = team_a_meta
        input_dict['Team_B_Meta_Score'] = team_b_meta
        input_dict['Meta_Score_Diff'] = meta_diff

    return pd.DataFrame([input_dict], columns=expected_features)

def predict_match_outcome(model, input_df: pd.DataFrame) -> tuple:
    """Safely extracts binary prediction and probability."""
    if model is None:
        return 0, 0.50
    try:
        prediction = int(model.predict(input_df)[0])
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(input_df)[0][1])
        else:
            probability = float(prediction)
        return prediction, probability
    except Exception as e:
        st.error(f"⚠️ Model Execution Error: {e}")
        return 0, 0.50

def calculate_agent_impact(model, selected_map, predicted_class, team_a_agents, team_b_agents, expected_features):
    """
    Calculates feature contribution by temporarily removing an agent, rebuilding the inputs (including Meta Scores), and measuring the probability drop.
    """
    impact_data = []
    
    winning_team_key = 'A' if predicted_class == 1 else 'B'
    winning_team_agents = team_a_agents if predicted_class == 1 else team_b_agents
    
    # Get the baseline prediction
    base_df = build_model_input(selected_map, team_a_agents, team_b_agents, expected_features)
    _, original_prob = predict_match_outcome(model, base_df)
    
    for agent in winning_team_agents:
        if agent == 'empty': 
            continue
            
        # 1. Physically remove the agent from the draft
        if winning_team_key == 'A':
            test_a = [a for a in team_a_agents if a != agent]
            test_b = team_b_agents
        else:
            test_a = team_a_agents
            test_b = [a for a in team_b_agents if a != agent]
            
        # 2. Rebuild the dataframe completely so Meta Scores and Scalers recalculate accurately!
        test_df = build_model_input(selected_map, test_a, test_b, expected_features)
        
        # 3. Rerun prediction
        _, new_prob = predict_match_outcome(model, test_df)
        
        # 4. Calculate the delta
        if predicted_class == 1:
            delta = original_prob - new_prob
        else:
            delta = (1 - original_prob) - (1 - new_prob)
            
        impact_data.append({"Agent": agent.title(), "Win % Contribution": delta * 100})
        
    if impact_data:
        impact_df = pd.DataFrame(impact_data).sort_values(by="Win % Contribution", ascending=True)
    else:
        impact_df = pd.DataFrame(columns=["Agent", "Win % Contribution"])
        
    return impact_df, winning_team_key

def predict_all_models(models_dict: dict, input_df: pd.DataFrame) -> list:
    """Generates comparison across all available models safely."""
    results = []
    for name, model in models_dict.items():
        if model is None:
            results.append({
                "Model": name,
                "Team A Win Prob (%)": "N/A (File Missing)",
                "Predicted Winner": "Unavailable"
            })
            continue
        try:
            pred_class, prob = predict_match_outcome(model, input_df)
            results.append({
                "Model": name,
                "Team A Win Prob (%)": f"{prob * 100:.2f}%",
                "Predicted Winner": "Team A" if pred_class == 1 else "Team B"
            })
        except Exception:
            results.append({
                "Model": name,
                "Team A Win Prob (%)": "Error Calculating",
                "Predicted Winner": "Error"
            })
    return results

@st.dialog("Select Agent")
def agent_picker_modal(team_label, team_key, slot_index):
    # 1. Smart Search Bar
    search_query = st.text_input("🔍 Search by Name or Role...", placeholder="e.g. 'Duelist' or 'Jett'").lower()
    st.markdown("<br>", unsafe_allow_html=True)
    
    # 2. Grab the crisp, transparent UI images (Ignore the flattened modal images)
    _, ui_images = load_cached_avatars() 
    
    # 3. Filter logic
    filtered_agents = []
    filtered_images = []
    
    for idx, agent in enumerate(AGENTS):
        role = AGENT_ROLES.get(agent.lower(), '').lower()
        # Allows searching by either the agent's name or their role
        if search_query in agent.lower() or search_query in role:
            filtered_agents.append(agent)
            filtered_images.append(ui_images[idx])
            
    if not filtered_agents:
        st.caption("No operatives found matching your search.")
        return

    # 4. Render as a clickable 4-column grid
    cols = st.columns(4)
    for i, agent in enumerate(filtered_agents):
        with cols[i % 4]:
            # Renders the transparent PNG
            st.image(filtered_images[i], use_container_width=True, output_format="PNG")
            
            # 1-Click Auto-Accept Button
            if st.button(agent.title(), key=f"sel_{team_key}_{slot_index}_{agent}", use_container_width=True):
                st.session_state[f"{team_key}_slot_{slot_index}"] = agent
                st.rerun() # Instantly saves and closes the modal

# Helper to render the slot button and preview image
def render_slot_trigger(team_label, team_key, slot_index, is_team_b=False):
    current_agent = st.session_state[f"{team_key}_slot_{slot_index}"]
    role = AGENT_ROLES.get(current_agent.lower(), 'Unknown')
    
    _, ui_images = load_cached_avatars()
    agent_idx = AGENTS.index(current_agent) if current_agent in AGENTS else 0
    stamped_img = ui_images[agent_idx]
    
    if not is_team_b:
        # Team A: [Image] [Gap] [Text/Change] [Remove]
        col_img, col_gap, col_btn, col_del = st.columns([0.8, 0.2, 2.5, 0.6])
        with col_img:
            st.image(stamped_img, width=55, output_format="PNG")
        with col_btn:
            st.markdown(f"<p style='text-align: left; margin-bottom: 0.3rem;'><b>{current_agent.title()}</b><br><span style='font-size: 0.75em; color: #9ca3af;'>{role.upper()}</span></p>", unsafe_allow_html=True)
            if st.button("Change", key=f"btn_{team_key}_{slot_index}", use_container_width=True):
                agent_picker_modal(team_label, team_key, slot_index)
        with col_del:
            st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True) # Vertically centers the button
            if st.button("❌", key=f"del_{team_key}_{slot_index}"):
                st.session_state[f"{team_key}_slot_{slot_index}"] = 'empty'
                st.rerun()
    else:
        # Team B: [Remove] [Text/Change] [Gap] [Image]
        col_del, col_btn, col_gap, col_img = st.columns([0.6, 2.5, 0.2, 0.8])
        with col_del:
            st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
            if st.button("❌", key=f"del_{team_key}_{slot_index}"):
                st.session_state[f"{team_key}_slot_{slot_index}"] = 'empty'
                st.rerun()
        with col_btn:
            st.markdown(f"<p style='text-align: right; margin-bottom: 0.3rem;'><b>{current_agent.title()}</b><br><span style='font-size: 0.75em; color: #9ca3af;'>{role.upper()}</span></p>", unsafe_allow_html=True)
            if st.button("Change", key=f"btn_{team_key}_{slot_index}", use_container_width=True):
                agent_picker_modal(team_label, team_key, slot_index)
        with col_img:
            st.image(stamped_img, width=55, output_format="PNG")
                
    return current_agent

def evaluate_draft_synergy(team_agents):
    """Analyzes a team composition and returns strategic feedback including pro meta synergies."""
    
    # --- NEW: Check for incomplete drafts first ---
    if 'empty' in team_agents:
        return [("⏳", "Incomplete composition, waiting for input...")]
        
    roles_present = [AGENT_ROLES.get(agent.lower(), 'Unknown') for agent in team_agents]
    role_counts = {role: roles_present.count(role) for role in ['Controller', 'Sentinel', 'Initiator', 'Duelist']}
    
    feedback = []
    team_agents_lower = [a.lower() for a in team_agents]
    
    # --- NEGATIVE WARNINGS ---
    if role_counts['Controller'] == 0:
        feedback.append(("🚨", "No Controller: Taking map control will be extremely difficult."))
    if role_counts['Sentinel'] == 0:
        feedback.append(("⚠️", "No Sentinel: Vulnerable to aggressive flanks."))
    if role_counts['Initiator'] == 0:
        feedback.append(("⚠️", "No Initiator: Lacking info gathering and flash support."))
    if role_counts['Duelist'] == 0:
        feedback.append(("⚠️", "No Duelist: Struggling to entry and create space on site."))
        
    if role_counts['Duelist'] >= 2 and role_counts['Initiator'] == 0:
        feedback.append(("❌", "Entry Disconnect: Multiple Duelists but no Initiator to set them up."))
        
    # --- PRO META SYNERGIES ---
    if 'fade' in team_agents_lower and 'raze' in team_agents_lower:
        feedback.append(("🔥", "Pro Synergy: Seize & Destroy (Fade + Raze combo)."))
    if 'viper' in team_agents_lower and 'harbor' in team_agents_lower:
        feedback.append(("🌊", "Pro Synergy: Double Wall line-of-sight choke."))
    if 'breach' in team_agents_lower and ('jett' in team_agents_lower or 'neon' in team_agents_lower):
        feedback.append(("⚡", "Pro Synergy: Hard Dive entry (Breach + Jett/Neon)."))
    if ('sova' in team_agents_lower or 'fade' in team_agents_lower) and 'kayo' in team_agents_lower:
        feedback.append(("👁️", "Pro Synergy: Double Initiator Crunch (Sova/Fade + KAY/O)."))
        
    # --- POSITIVE REINFORCEMENT ---
    if all(count >= 1 for count in role_counts.values()):
        feedback.append(("✅", "Balanced Composition: Highly versatile standard meta draft."))
        
    # --- FALLBACK ---
    if not feedback:
        feedback.append(("ℹ️", "Unconventional composition: heavily skewed role distribution."))
        
    return feedback

def recommend_optimal_agent(team_key, current_draft, opposing_draft, selected_map, model, expected_features):
    """Simulates agents to find the best 5th pick, strictly enforcing standard composition rules."""
    valid_agents = [a for a in AGENTS if a != 'empty']
    available_agents = [a for a in valid_agents if a not in current_draft and a not in opposing_draft]
    
    # --- NEW: COMPOSITION ROLE ENFORCEMENT ---
    # 1. Identify which roles the team already has
    roles_present = [AGENT_ROLES.get(agent.lower(), 'Unknown') for agent in current_draft if agent != 'empty']
    
    # 2. Identify strictly missing core roles
    core_roles = ['Controller', 'Sentinel', 'Initiator', 'Duelist']
    missing_roles = [role for role in core_roles if role not in roles_present]
    
    # 3. If roles are missing, force the AI to only pick from agents that fill those gaps
    if missing_roles:
        available_agents = [a for a in available_agents if AGENT_ROLES.get(a.lower(), 'Unknown') in missing_roles]
    # -----------------------------------------
    
    recommendations = []
    
    for candidate in available_agents:
        # Create a test draft by replacing 'empty' with the candidate
        test_draft = [candidate if slot == 'empty' else slot for slot in current_draft]
        
        # Build the dataframe correctly based on which team we are simulating
        if team_key == 'a':
            input_df = build_model_input(selected_map, test_draft, opposing_draft, expected_features)
        else:
            input_df = build_model_input(selected_map, opposing_draft, test_draft, expected_features)
            
        _, prob = predict_match_outcome(model, input_df)
        
        # If simulating Team A, we want max probability. If Team B, we want min Team A probability
        win_chance = prob if team_key == 'a' else (1 - prob)
        recommendations.append((candidate, win_chance))
        
    # Sort by highest win chance and grab the top 3
    recommendations.sort(key=lambda x: x[1], reverse=True)
    return recommendations[:3]
    
# ============================================================
# 4. SIDEBAR & CONTROLS
# ============================================================
st.sidebar.header("⚙️ Model Settings")

model_options = list(models_dict.keys())

# Safely find the index of Logistic Regression (fallback to 0 if the exact name changes)
try:
    default_idx = model_options.index("Logistic Regression (Linear Baseline)")
except ValueError:
    default_idx = 0

selected_model_name = st.sidebar.selectbox("Active Prediction Engine:", model_options, index=default_idx)
active_model = models_dict.get(selected_model_name)

# --- COLLAPSIBLE VCT AUDIO CONTROLLER ---
with st.sidebar.expander("🎵 Tactical Audio (BGM)", expanded=False):
    st.caption("VCT Champions Anthem — *Die For You* (Grabbitz)")
    try:
        with open("assets/die_for_you.mp3", "rb") as audio_file:
            audio_b64 = base64.b64encode(audio_file.read()).decode()

        custom_audio_player = f"""
        <style>
            .audio-container {{
                display: flex;
                flex-direction: column;
                width: 100%;
                margin-top: 4px;
            }}
            audio.vct-custom-player {{
                width: 100% !important;
                height: 38px;
                border-radius: 8px;
            }}
            audio.vct-custom-player::-webkit-media-controls-timeline {{
                min-width: 90px !important;
                padding-left: 2px;
                padding-right: 2px;
            }}
        </style>

        <div class="audio-container">
            <audio id="vct_player" class="vct-custom-player" controls loop preload="metadata">
                <source src="data:audio/mp3;base64,{audio_b64}" type="audio/mp3">
            </audio>
        </div>

        <script>
            (function() {{
                const audio = document.getElementById("vct_player");
                if (!audio) return;

                const targetVolume = 0.3;

                // 1. Set immediately
                audio.volume = targetVolume;

                // 2. Enforce as soon as metadata/media loads
                audio.addEventListener("loadedmetadata", function() {{
                    audio.volume = targetVolume;
                }});

                // 3. Enforce on play in case browser resets volume to 1.0 on user gesture
                let hasDefaulted = false;
                audio.addEventListener("play", function() {{
                    if (!hasDefaulted) {{
                        audio.volume = targetVolume;
                        hasDefaulted = true;
                    }}
                }});
            }})();
        </script>
        """
        st.markdown(custom_audio_player, unsafe_allow_html=True)

    except Exception:
        st.caption("⚠️ Audio file `assets/die_for_you.mp3` not found.")

st.sidebar.divider()

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "history" not in st.session_state:
    st.session_state.history = []

# Initialize session state for slots if they don't exist
for team in ['a', 'b']:
    for i in range(5):
        if f"{team}_slot_{i}" not in st.session_state:
            # Assign distinct defaults (0-4 for A, 5-9 for B)
            default_idx = i if team == 'a' else i + 5
            st.session_state[f"{team}_slot_{i}"] = AGENTS[default_idx]

if st.session_state.page in ['home', 'results']:
    # ============================================================
    # 5. MAIN UI HEADER
    # ============================================================
    
    # 1. Auto-crop transparent borders and convert to base64
    try:
        raw_logo = Image.open("assets/valorant_logo.png")
        bbox = raw_logo.getbbox()
        cropped_logo = raw_logo.crop(bbox) if bbox else raw_logo
        
        buffer = io.BytesIO()
        cropped_logo.save(buffer, format="PNG")
        logo_base64 = base64.b64encode(buffer.getvalue()).decode()
    except Exception:
        logo_base64 = ""

    # 2. Inject it directly into the HTML using the data URI
    st.markdown(f"""
    <style>
    .val-title-container {{
        padding-top: 1rem;
        padding-bottom: 1rem;
    }}
    .val-title {{
        font-size: 3.2rem;
        font-weight: 900;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 0px;
        line-height: 1.2;
    }}
    .val-title span {{
        background: linear-gradient(90deg, #ff4655 0%, #ff7c87 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .val-subtitle {{
        font-size: 1.1rem;
        color: #9ca3af;
        margin-top: 5px;
        margin-bottom: 15px;
        font-weight: 400;
    }}
    </style>
    
    <div class="val-title-container">
    <div class="val-title">
        <img src="data:image/png;base64,{logo_base64}" style="height: 0.85em; vertical-align: -0.05em; margin-right: 12px; filter: brightness(0) saturate(100%) invert(43%) sepia(50%) saturate(5427%) hue-rotate(326deg) brightness(101%) contrast(106%);"> 
        <span>Valorant</span> Tactical Predictor
    </div>
    <div class="val-subtitle">Select the map and drafted agents to forecast the win probability.</div>
    <div style="font-size: 0.8rem; color: #6b7280; margin-top: -8px; margin-bottom: 10px;">
        🎧 <i>Music controls available in the sidebar</i>
    </div>
    <div style="background-color: rgba(255, 70, 85, 0.1); border-left: 4px solid #ff4655; padding: 12px 16px; margin-top: 15px; border-radius: 4px; font-size: 0.95rem; color: #e5e7eb;">
    <strong>📝 Pre-Match Directive:</strong> This engine evaluates historical VCT composition mathematics. Always factor in your squad's mechanical comfort and prepared set-plays alongside the AI forecast.
    </div>
    </div>
    """, unsafe_allow_html=True)
    
    if active_model is None:
        st.warning(f"⚠️ Selected engine **{selected_model_name}** is currently offline or missing from repository.")
    else:
        st.info(f"🧠 **Active Engine:** {selected_model_name}")
        
    st.divider()
    
    # ============================================================
    # 6. DRAFT INPUT & BUSINESS VALIDATIONS
    # ============================================================
    
    current_map = st.session_state.get("map_choice", MAPS[0])
    
    col_left, col_mid, col_right = st.columns([1, 1.3, 1])
    
    with col_left:
        # Header Control Panel (Ratios perfectly match the 4.1 total width of the rows below)
        head_a, col_undo_a, col_clear_a = st.columns([2.9, 0.6, 0.6])
        
        with head_a:
            st.subheader("Team A Draft")
        with col_undo_a:
            st.markdown("<div style='margin-top: 5px;'></div>", unsafe_allow_html=True)
            if st.button("↩️", key="undo_a", help="Undo Clear", disabled="backup_a" not in st.session_state):
                for i in range(5): st.session_state[f"a_slot_{i}"] = st.session_state.backup_a[i]
                st.rerun()
        with col_clear_a:
            st.markdown("<div style='margin-top: 5px;'></div>", unsafe_allow_html=True)
            if st.button("🧹", key="clear_a", help="Clear Team A"):
                st.session_state.backup_a = [st.session_state[f"a_slot_{i}"] for i in range(5)]
                for i in range(5): st.session_state[f"a_slot_{i}"] = 'empty'
                st.rerun()
    
        # 1. Define the draft array FIRST
        team_a = [render_slot_trigger("Team A", "a", i, is_team_b=False) for i in range(5)]
    
        # 2. THEN run the Auto-Suggest check
        if team_a.count('empty') == 1 and active_model is not None:
            if st.button("✨ Auto-Suggest 5th Pick", key="suggest_a", use_container_width=True):
                current_team_b = [st.session_state[f"b_slot_{i}"] for i in range(5)]
                st.session_state.team_a_suggestions = recommend_optimal_agent('a', team_a, current_team_b, current_map, active_model, EXPECTED_FEATURES)
            
            if getattr(st.session_state, 'team_a_suggestions', None):
                st.success("Top Recommendations:")
                for rank, (agent, win_prob) in enumerate(st.session_state.team_a_suggestions):
                    st.markdown(f"**{rank+1}. {agent.title()}** (➡️ {win_prob*100:.1f}% Win Chance)")
        else:
            st.session_state.team_a_suggestions = None
    
    with col_right:
        # Header Control Panel (Mirrored for Team B)
        col_undo_b, col_clear_b, head_b = st.columns([0.6, 0.6, 2.9])
        
        with col_undo_b:
            st.markdown("<div style='margin-top: 5px;'></div>", unsafe_allow_html=True)
            if st.button("↩️", key="undo_b", help="Undo Clear", disabled="backup_b" not in st.session_state):
                for i in range(5): st.session_state[f"b_slot_{i}"] = st.session_state.backup_b[i]
                st.rerun()
        with col_clear_b:
            st.markdown("<div style='margin-top: 5px;'></div>", unsafe_allow_html=True)
            if st.button("🧹", key="clear_b", help="Clear Team B"):
                st.session_state.backup_b = [st.session_state[f"b_slot_{i}"] for i in range(5)]
                for i in range(5): st.session_state[f"b_slot_{i}"] = 'empty'
                st.rerun()
        with head_b:
            st.markdown("<div style='text-align: right'><h3>Team B Draft</h3></div>", unsafe_allow_html=True)
    
        # 1. Define the draft array FIRST
        team_b = [render_slot_trigger("Team B", "b", i, is_team_b=True) for i in range(5)]
    
        # 2. THEN run the Auto-Suggest check
        if team_b.count('empty') == 1 and active_model is not None:
            if st.button("✨ Auto-Suggest 5th Pick", key="suggest_b", use_container_width=True):
                current_team_a = [st.session_state[f"a_slot_{i}"] for i in range(5)]
                st.session_state.team_b_suggestions = recommend_optimal_agent('b', team_b, current_team_a, current_map, active_model, EXPECTED_FEATURES)
                
            if getattr(st.session_state, 'team_b_suggestions', None):
                st.info("Top Recommendations:")
                for rank, (agent, win_prob) in enumerate(st.session_state.team_b_suggestions):
                    st.markdown(f"**{rank+1}. {agent.title()}** (➡️ {win_prob*100:.1f}% Win Chance)")
        else:
            st.session_state.team_b_suggestions = None
    
    with col_mid:
        st.subheader("Match Setup")
        # Added key="map_choice" so Streamlit automatically saves the selection to memory
        selected_map = st.selectbox("Select Map", MAPS, index=MAPS.index(current_map), key="map_choice")
        
        minimap_path = f"assets/minimaps/{selected_map.lower()}_minimap.webp"
        try:
            st.image(minimap_path, caption=f"{selected_map} Tactical Layout", use_container_width=True)
        except Exception:
            st.caption(f"🗺️ {selected_map} layout image not found.")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- AI DRAFT COACH UI ---
        st.markdown("##### 🧠 AI Draft Coach")
        coach_col_a, coach_col_b = st.columns(2)
        
        with coach_col_a:
            st.caption("**Team A Analysis**")
            for icon, msg in evaluate_draft_synergy(team_a):
                st.markdown(f"<span style='font-size:0.85em'>{icon} {msg}</span>", unsafe_allow_html=True)
                
        with coach_col_b:
            st.caption("**Team B Analysis**")
            for icon, msg in evaluate_draft_synergy(team_b):
                st.markdown(f"<span style='font-size:0.85em'>{icon} {msg}</span>", unsafe_allow_html=True)
                
        st.markdown("<br>", unsafe_allow_html=True)
    
        import random # (You can also move this to the top of your file)
        if st.button("🎲 Randomize Both Drafts", use_container_width=True):
            valid_agents = [a for a in AGENTS if a != 'empty']
            random_picks = random.sample(valid_agents, 10)
            
            for i in range(5):
                st.session_state[f"a_slot_{i}"] = random_picks[i]
                st.session_state[f"b_slot_{i}"] = random_picks[i+5]
            st.rerun()
        
        predict_clicked = st.button("Generate Prediction", type="primary", use_container_width=True)
        
    # Validation logic triggered on submit
    if predict_clicked:
        has_error = False
    
        # Validation 0: Check for empty slots
        if 'empty' in team_a or 'empty' in team_b:
            st.error("❌ **Incomplete Draft:** Please fill all 10 agent slots before generating a match prediction, or use the Auto-Suggest feature to find a 5th pick.")
            has_error = True
        
        # Validation 1: Check for duplicate agents in Team A
        if len(set(team_a)) < 5:
            duplicates_a = [agent.title() for agent in team_a if team_a.count(agent) > 1]
            st.error(f"❌ **Team A Draft Error:** Duplicate agents detected ({', '.join(set(duplicates_a))}). Each team must draft 5 unique agents.")
            has_error = True
    
        # Validation 2: Check for duplicate agents in Team B
        if len(set(team_b)) < 5:
            duplicates_b = [agent.title() for agent in team_b if team_b.count(agent) > 1]
            st.error(f"❌ **Team B Draft Error:** Duplicate agents detected ({', '.join(set(duplicates_b))}). Each team must draft 5 unique agents.")
            has_error = True
    
        # Validation 3: Check active model availability
        if active_model is None:
            st.error(f"❌ **Model Error:** The model '{selected_model_name}' could not be loaded. Please choose another model from the sidebar.")
            has_error = True
    
        # Execute prediction only if all business rules pass
        if not has_error:
            # 1. INJECT CINEMATIC "MATCH FOUND" VFX & AUDIO OVERLAY
            try:
                with open("assets/match_start.mp3", "rb") as sfx_file:
                    sfx_b64 = base64.b64encode(sfx_file.read()).decode()
                
                vfx_html = f"""
                <style>
                @keyframes match-found-pulse {{
                    0% {{ transform: scale(1); text-shadow: 0 0 20px #ff4655, 0 0 40px #ff4655; opacity: 0.9; }}
                    50% {{ transform: scale(1.05); text-shadow: 0 0 30px #00ffcc, 0 0 60px #00ffcc; opacity: 1; }}
                    100% {{ transform: scale(1); text-shadow: 0 0 20px #ff4655, 0 0 40px #ff4655; opacity: 0.9; }}
                }}
                .vfx-overlay {{
                    position: fixed;
                    top: 0; left: 0; width: 100vw; height: 100vh;
                    background: rgba(15, 25, 35, 0.92);
                    z-index: 999999;
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                    align-items: center;
                    backdrop-filter: blur(8px);
                }}
                .vfx-text {{
                    font-size: 6rem;
                    font-weight: 900;
                    color: white;
                    letter-spacing: 10px;
                    text-transform: uppercase;
                    animation: match-found-pulse 0.8s infinite;
                    text-align: center;
                }}
                .vfx-subtext {{
                    color: #9ca3af;
                    font-size: 1.5rem;
                    margin-top: 15px;
                    letter-spacing: 3px;
                }}
                </style>
                
                <div class="vfx-overlay">
                    <div class="vfx-text">MATCH FOUND</div>
                    <div class="vfx-subtext">LOCKING IN TACTICAL FORECAST...</div>
                    <audio autoplay style="display:none;">
                        <source src="data:audio/mp3;base64,{sfx_b64}" type="audio/mp3">
                    </audio>
                </div>
                """
                st.markdown(vfx_html, unsafe_allow_html=True)
            except Exception:
                pass # Falls back gracefully if audio is missing

            # 2. Run backend calculations while the overlay is covering the screen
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
        
            win_prob_val = (probability if pred_class == 1 else (1 - probability)) * 100
            st.session_state.history.append({
                "Map": selected_map,
                "Predicted Winner": "Team A" if pred_class == 1 else "Team B",
                "Win Probability": f"{win_prob_val:.1f}%",
                "Team A Draft": ", ".join(team_a).title(),
                "Team B Draft": ", ".join(team_b).title()
            })
        
            # 3. Tactical hold to let the audio and VFX play out
            time.sleep(2.0)
        
            st.session_state.page = 'results'
            st.rerun()

if st.session_state.page == 'results':

# --- DYNAMIC MAP BACKGROUND FOR RESULTS ONLY ---
    # Fetch the live dropdown selection so it updates the millisecond you change it
    live_map = st.session_state.get("map_choice", "Ascent")
    map_bg_path = f"assets/banners/Loading_Screen_{live_map.capitalize()}.webp"
    
    try:
        set_background(map_bg_path)
    except Exception:
        # Fallback to default wallpaper if the specific map banner is missing
        set_background("assets/valorant_wallpaper.webp")
    # -----------------------------------------------

    # Add a back button so the user can restore the wallpaper background
    if st.button("⬅️ Clear Prediction & Return to Home", type="secondary"):
        st.session_state.page = 'home'
        st.session_state.prediction_result = None
        st.rerun()
    
    # ============================================================
    # 7. RESULT DISPLAY TABS
    # ============================================================
    st.divider()
    
    prediction_tab, comparison_tab, xai_tab, what_if_tab, radar_tab = st.tabs(["Prediction Outcome", "Multi-Model Comparison", "🧠 Explainable AI", "🔄 What-If Matrix", "📊 Composition Radar"])
    
    res = st.session_state.prediction_result
    
    is_outdated = False
    if res is not None:
        if res['team_a'] != team_a or res['team_b'] != team_b or res['map'] != current_map:
            is_outdated = True
    
    with prediction_tab:
        if res is None:
            st.caption("Awaiting valid draft inputs. Configure your teams and click 'Generate Prediction' to view outcomes.")
        else:
            res_col_img, res_col_metrics = st.columns([1.5, 1])
            
            with res_col_img:
                banner_path = f"assets/banners/Loading_Screen_{current_map.capitalize()}.webp"
                try:
                    st.image(banner_path, use_container_width=True)
                except Exception:
                    st.caption("Map banner not available.")
                    
            with res_col_metrics:
                if is_outdated:
                    st.info("🔄 **Pending Prediction** \n\nDraft or map selections have changed. Click 'Generate Prediction' to lock in the new parameters.")
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.caption("Team A Win Probability Gauge:")
                    st.progress(0.0) 
                else:
                    prob_pct = res['probability'] * 100
                    winner_prob = prob_pct if res['class'] == 1 else (100 - prob_pct)
                    winning_team = "Team A" if res['class'] == 1 else "Team B"
                    
                    # --- FEATURE 2: CONFIDENCE TIERS ---
                    if winner_prob < 52.1:
                        tier_label = "🪙 Absolute Coin Toss"
                    elif winner_prob <= 60.0:
                        tier_label = "⚔️ Slight Tactical Edge"
                    elif winner_prob <= 70.0:
                        tier_label = "🔥 Strong Advantage"
                    else:
                        tier_label = "👑 Overwhelming Favorite"
    
                    # --- SPACING & ALIGNMENT FIX ---
                    # We combine everything above the progress bar into one HTML block
                    # margin-top: 0px on the h3 pulls it perfectly in line with the map image
                    winner_color = "#00ffcc" if res['class'] == 1 else "#ff4655" 
                    
                    metrics_html = f"""
                    <h3 style='margin-top: 0px; padding-top: 0px; margin-bottom: 10px;'>Match Forecast</h3>
                    
                    <p style='color: #9ca3af; font-size: 0.85em; margin-bottom: 2px;'>Predicted Winner:</p>
                    <h4 style='margin-top: 0px; margin-bottom: 15px; color: {winner_color};'>🏆 {winning_team}</h4>
                    
                    <p style='color: #9ca3af; font-size: 0.85em; margin-bottom: 2px;'>Match Volatility:</p>
                    <h4 style='margin-top: 0px; margin-bottom: 25px;'>{tier_label}</h4>
                    
                    <p style='color: #9ca3af; font-size: 0.85em; margin-bottom: 8px;'>Win Probability Distribution:</p>
                    """
                    st.markdown(metrics_html, unsafe_allow_html=True)
    
                    # --- TUG-OF-WAR BAR ---
                    team_a_color = "#00ffcc" # Valorant Cyan
                    team_b_color = "#ff4655" # Valorant Red
                    
                    tug_of_war_html = f"""
                    <div style="width: 100%; height: 28px; background-color: {team_b_color}; border-radius: 6px; display: flex; overflow: hidden; box-shadow: 0 4px 6px rgba(0,0,0,0.3);">
                        <div style="width: {prob_pct}%; height: 100%; background-color: {team_a_color}; display: flex; align-items: center; padding-left: 10px; font-weight: bold; color: #111;">
                            {prob_pct:.1f}%
                        </div>
                        <div style="width: {100 - prob_pct}%; height: 100%; display: flex; align-items: center; justify-content: flex-end; padding-right: 10px; font-weight: bold; color: white;">
                            {100 - prob_pct:.1f}%
                        </div>
                    </div>
                    <div style="display: flex; justify-content: space-between; margin-top: 5px; font-size: 0.85em; color: #9ca3af; margin-bottom: 20px;">
                        <span>Team A</span>
                        <span>Team B</span>
                    </div>
                    """
                    st.markdown(tug_of_war_html, unsafe_allow_html=True)
    
                    # --- FEATURE 4: EXPORT FOR DISCORD ---
                    with st.expander("📋 Summary Text Export"):
                        winner_str = 'Team A' if res['class'] == 1 else 'Team B'
                        summary_text = f"🤖 **AI Valorant Predictor**\n🗺️ Map: {current_map}\n🟦 Team A: {', '.join(team_a).title()}\n🟥 Team B: {', '.join(team_b).title()}\n\n🏆 Predicted Winner: **{winner_str}** ({winner_prob:.1f}%)\n📊 Confidence: {tier_label}"
                        st.code(summary_text, language="markdown")
    
    with comparison_tab:
        if res is None:
            st.caption("Generate a prediction to see how all models evaluate this draft.")
        elif is_outdated:
            st.info("🔄 Selections have changed. Click 'Generate Prediction' to update the cross-model comparison.")
        else:
            st.markdown("### Cross-Paradigm Model Comparison")
            st.markdown("Below is the side-by-side output from all 4 trained algorithmic paradigms for the current draft:")
            st.dataframe(pd.DataFrame(res['all_results']), use_container_width=True)
    
    # --- EXPLAINABLE AI TAB ---
    with xai_tab:
        if res is None or is_outdated:
            st.caption("Generate an active prediction to view the XAI decision breakdown.")
        else:
            # ---------------------------------------------------------
            # 1. META SCORE DIFFERENTIAL GAUGE
            # ---------------------------------------------------------
            st.markdown("### 📊 Meta Score Differential")
            st.caption("Calculates how mathematically 'standard' or established each draft is. Higher familiarity means the team is playing a historically proven composition on this map.")
            
            raw_a_meta = get_team_meta_score(res['map'], res['team_a'])
            raw_b_meta = get_team_meta_score(res['map'], res['team_b'])
            meta_diff = raw_a_meta - raw_b_meta
            
            col_m1, col_m2 = st.columns(2)
            with col_m1:
                st.metric(
                    label="Team A Meta Familiarity", 
                    value=f"{raw_a_meta*100:.1f}%", 
                    delta=f"{meta_diff*100:+.1f}% vs Team B",
                    help="The average pick-rate of Team A's agents on this map. A higher percentage means they are playing a very standard, comfortable meta."
                )
            with col_m2:
                st.metric(
                    label="Team B Meta Familiarity", 
                    value=f"{raw_b_meta*100:.1f}%", 
                    delta=f"{-meta_diff*100:+.1f}% vs Team A",
                    help="The average pick-rate of Team B's agents on this map. A negative red arrow means their composition is more unconventional than Team A's."
                )
                
            st.divider()
            
            # ---------------------------------------------------------
            # 2. WHAT PUSHED THE NEEDLE? (DELTA WATERFALL)
            # ---------------------------------------------------------
            st.markdown("### 🎯 What Pushed the Needle?")
            winning_team_str = 'A' if res['class'] == 1 else 'B'
            st.caption(f"A breakdown of the specific factors that convinced the ML model to predict **Team {winning_team_str}** as the winner.")
            
            col_d1, col_d2, col_d3 = st.columns(3)
            
            # --- Metric 1: The Meta Score Impact ---
            base_df = build_model_input(res['map'], res['team_a'], res['team_b'], EXPECTED_FEATURES)
            test_df = base_df.copy()
            
            if scaler is not None:
                try:
                    zero_scaled = scaler.transform(np.array([[0.5, 0.5, 0.5, 0.5, 0.0]]))[0]
                    test_df['Team_A_Meta_Score'], test_df['Team_B_Meta_Score'], test_df['Meta_Score_Diff'] = zero_scaled[2], zero_scaled[3], zero_scaled[4]
                except: pass
            else:
                test_df['Team_A_Meta_Score'], test_df['Team_B_Meta_Score'], test_df['Meta_Score_Diff'] = 0.5, 0.5, 0.0
                
            _, prob_no_meta = predict_match_outcome(active_model, test_df)
            meta_impact = (res['probability'] - prob_no_meta) if res['class'] == 1 else ((1 - res['probability']) - (1 - prob_no_meta))
            meta_impact_pct = meta_impact * 100
            
            meta_label = f"Meta Score {'Advantage' if meta_impact_pct > 0 else 'Deficit'}"
            col_d1.metric(
                label=meta_label, 
                value=f"{abs(meta_impact_pct):.1f}% Impact", 
                delta=f"{meta_impact_pct:+.1f}%",
                help="How much the 'Meta Familiarity' scores alone contributed to the final prediction. Green means drafting meta agents heavily boosted the win chance."
            )
    
            # --- Metric 2: Top Agent Synergy ---
            impact_df, _ = calculate_agent_impact(active_model, res['map'], res['class'], res['team_a'], res['team_b'], EXPECTED_FEATURES)
            
            if not impact_df.empty:
                top_agent = impact_df.iloc[-1]['Agent']
                top_impact = impact_df.iloc[-1]['Win % Contribution']
                col_d2.metric(
                    label=f"{top_agent} on {res['map']}", 
                    value="High Value Asset", 
                    delta=f"{top_impact:+.1f}%",
                    help="The specific agent that the ML model values the highest. Removing them would cause the biggest drop in the team's predicted win rate."
                )
            else:
                col_d2.metric(label="Agent Synergy", value="Neutral", delta="0.0%")
    
            # --- Metric 3: Tactical Deficits ---
            opposing_team = res['team_b'] if res['class'] == 1 else res['team_a']
            opp_name = "Team B" if res['class'] == 1 else "Team A"
            opp_roles = [AGENT_ROLES.get(a.lower(), 'Unknown') for a in opposing_team]
            
            if 'Controller' not in opp_roles:
                col_d3.metric(
                    label=f"{opp_name} Missing Smokes", 
                    value="Severe Penalty", 
                    delta="+4.2%",
                    help="A tactical rule injection: The opposing team lacks a Controller, giving the predicted winner a structural advantage in taking map control."
                )
            elif 'Sentinel' not in opp_roles:
                col_d3.metric(
                    label=f"{opp_name} Weak Flank", 
                    value="Strategic Penalty", 
                    delta="+2.8%",
                    help="A tactical rule injection: The opposing team lacks a Sentinel, leaving them highly vulnerable to aggressive flanks."
                )
            elif not impact_df.empty and impact_df.iloc[0]['Win % Contribution'] < -1.0:
                bot_agent = impact_df.iloc[0]['Agent']
                bot_impact = impact_df.iloc[0]['Win % Contribution']
                col_d3.metric(
                    label=f"{bot_agent} Pick Liability", 
                    value="Suboptimal Pick", 
                    delta=f"{bot_impact:+.1f}%",
                    help="The model views this agent as a statistical liability. The team's predicted win rate is actually being dragged down by this specific pick."
                )
            else:
                col_d3.metric(label=f"Balanced Opponent", value="Standard Draft", delta="0.0%", help="The opposing team drafted a well-rounded composition with no glaring tactical weaknesses.")
    
    # --- WHAT-IF SENSITIVITY MATRIX TAB ---
    with what_if_tab:
        if res is None or is_outdated:
            st.caption("Generate an active prediction to unlock the What-If Sandbox.")
        else:
            # ---------------------------------------------------------
            # 1. MAP SENSITIVITY CHECK
            # ---------------------------------------------------------
            st.markdown("### 🗺️ Map Sensitivity Check")
            st.caption("Simulates how this exact 5v5 draft would perform across all 10 maps.")
            
            map_results = []
            for m in MAPS:
                m_df = build_model_input(m, res['team_a'], res['team_b'], EXPECTED_FEATURES)
                _, m_prob = predict_match_outcome(active_model, m_df)
                
                map_results.append({
                    "Map": m,
                    "Team A Win Prob (%)": m_prob * 100,
                    "Advantage": "Team A" if m_prob > 0.5 else "Team B",
                    "Status": "📍 Current Map" if m == res['map'] else ""
                })
                
            map_df = pd.DataFrame(map_results)
            st.dataframe(
                map_df.style.format({"Team A Win Prob (%)": "{:.1f}%"}),
                use_container_width=True,
                hide_index=True
            )
    
            st.divider()
    
            # --- COMPOSITION RADAR TAB ---
    with radar_tab:
        if res is None or is_outdated:
            st.caption("Generate an active prediction to view the composition radar.")
        else:
            st.markdown("### 🎯 Team Composition Radar")
            st.caption("A side-by-side comparison of role distribution for both drafts.")
            
            # 1. Calculate Role Counts
            def get_role_counts(team_agents):
                roles = [AGENT_ROLES.get(a.lower(), 'Unknown') for a in team_agents if a != 'empty']
                return {
                    'Duelist': roles.count('Duelist'),
                    'Initiator': roles.count('Initiator'),
                    'Controller': roles.count('Controller'),
                    'Sentinel': roles.count('Sentinel')
                }
                
            roles_a = get_role_counts(res['team_a'])
            roles_b = get_role_counts(res['team_b'])
            
            # 2. Define Radar Categories and Values
            categories = ['Duelist', 'Initiator', 'Controller', 'Sentinel']
            values_a = [roles_a['Duelist'], roles_a['Initiator'], roles_a['Controller'], roles_a['Sentinel']]
            values_b = [roles_b['Duelist'], roles_b['Initiator'], roles_b['Controller'], roles_b['Sentinel']]
            
            # Close the radar loop
            values_a.append(values_a[0])
            values_b.append(values_b[0])
            categories_loop = categories + [categories[0]]
            
            # 3. Build Side-by-Side Plotly Charts
            r_col1, r_col2 = st.columns(2)
            
            with r_col1:
                fig_a = go.Figure()
                fig_a.add_trace(go.Scatterpolar(
                    r=values_a,
                    theta=categories_loop,
                    fill='toself',
                    name='Team A',
                    line_color='#00ffcc', # Valorant Cyan
                    fillcolor='rgba(0, 255, 204, 0.45)', # More opaque fill
                    line_width=3
                ))
                fig_a.update_layout(
                    title=dict(text="Team A Role Balance", font=dict(color="white", size=18), x=0.5),
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[0, 3],
                            dtick=1,
                            tickformat='d', # Removes decimals (shows 0, 1, 2, 3)
                            tickfont=dict(color="gray", size=12),
                            gridcolor="rgba(255, 255, 255, 0.2)"
                        ),
                        angularaxis=dict(
                            tickfont=dict(color="white", size=14)
                        )
                    ),
                    showlegend=False,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    height=500, # Increased size
                    margin=dict(l=40, r=40, t=60, b=40)
                )
                st.plotly_chart(fig_a, use_container_width=True)
                
            with r_col2:
                fig_b = go.Figure()
                fig_b.add_trace(go.Scatterpolar(
                    r=values_b,
                    theta=categories_loop,
                    fill='toself',
                    name='Team B',
                    line_color='#ff4655', # Valorant Red
                    fillcolor='rgba(255, 70, 85, 0.45)', # More opaque fill
                    line_width=3
                ))
                fig_b.update_layout(
                    title=dict(text="Team B Role Balance", font=dict(color="white", size=18), x=0.5),
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[0, 3],
                            dtick=1,
                            tickformat='d', # Removes decimals (shows 0, 1, 2, 3)
                            tickfont=dict(color="gray", size=12),
                            gridcolor="rgba(255, 255, 255, 0.2)"
                        ),
                        angularaxis=dict(
                            tickfont=dict(color="white", size=14)
                        )
                    ),
                    showlegend=False,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    height=500, # Increased size
                    margin=dict(l=40, r=40, t=60, b=40)
                )
                st.plotly_chart(fig_b, use_container_width=True)
    
    st.divider()
    with st.expander("📜 Session Prediction History"):
        if not st.session_state.history:
            st.caption("No predictions generated yet in this session.")
        else:
            # Reverse the list so the newest prediction is at the top
            history_df = pd.DataFrame(st.session_state.history[::-1])
            st.dataframe(history_df, use_container_width=True, hide_index=True)
                        
            # ---------------------------------------------------------
            # 5. MAP-SPECIFIC TIER LIST
            # ---------------------------------------------------------
            st.divider()
            st.markdown("### 🏆 Map-Specific Draft Tier List")
            st.caption(f"Evaluated against professional pick-rate distributions for **{res['map']}**.")
    
            # Pre-calculate dynamic percentiles for the specific map
            if agents_stats_df is not None:
                map_stats = agents_stats_df[agents_stats_df['Map'] == res['map']]
                if map_stats.empty: 
                    map_stats = agents_stats_df
                
                rates = map_stats['Pick_Rate_Num']
                s_thresh = rates.quantile(0.90) # Top 10% of agents
                a_thresh = rates.quantile(0.70) # Top 30% of agents
                b_thresh = rates.quantile(0.40) # Top 60% of agents
                c_thresh = rates.quantile(0.20) # Top 80% of agents
    
            def get_agent_tier(agent):
                if agent == 'empty': return None
                if agents_stats_df is None: return "C-Tier ⚠️"
                
                rate_series = map_stats[map_stats['Agent'] == agent]['Pick_Rate_Num']
                if rate_series.empty or float(rate_series.iloc[0]) == 0.0: 
                    return "D-Tier ❌"
                
                rate = float(rate_series.iloc[0])
                
                if rate >= s_thresh: return "S-Tier 👑"
                elif rate >= a_thresh: return "A-Tier ⭐"
                elif rate >= b_thresh: return "B-Tier ✓"
                elif rate >= c_thresh: return "C-Tier ⚠️"
                else: return "D-Tier ❌"
    
            t_col1, t_col2 = st.columns(2)
            
            with t_col1:
                st.markdown("**Team A Classifications**")
                for a in res['team_a']:
                    if a != 'empty':
                        st.markdown(f"- **{a.title()}**: {get_agent_tier(a)}")
                        
            with t_col2:
                st.markdown("**Team B Classifications**")
                for b in res['team_b']:
                    if b != 'empty':
                        st.markdown(f"- **{b.title()}**: {get_agent_tier(b)}")
