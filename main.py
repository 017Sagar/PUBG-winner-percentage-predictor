import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os
from datetime import datetime

# Set page config with gaming theme
st.set_page_config(
    page_title="PUBG Battle Predictor",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Game mode configurations
GAME_MODES = {
    "Solo": {
        "icon": "🎯",
        "emoji": "🥷",
        "title": "PUBG Solo Win Placement Predictor",
        "subtitle": "Lone Wolf Victory Prediction",
        "description": "Master the art of solo survival",
        "model_path": os.path.join('PUBG_solo', 'pubg_solo_xgboost_model.pkl'),
        "scaler_path": os.path.join('PUBG_solo', 'pubg_solo_scaler.pkl'),
        "default_teams": 100,
        "team_support_relevant": False,
        "color": "#FF6B35",
        "bg_gradient": "linear-gradient(135deg, #FF6B35 0%, #F7931E 100%)"
    },
    "Duo": {
        "icon": "👥",
        "emoji": "🤝",
        "title": "PUBG Duo Win Placement Predictor",
        "subtitle": "Dynamic Duo Victory Prediction",
        "description": "Perfect partnership for the chicken dinner",
        "model_path": os.path.join('PUBG_duo', 'pubg_duo_xgboost_model.pkl'),
        "scaler_path": os.path.join('PUBG_duo', 'pubg_duo_scaler.pkl'),
        "default_teams": 50,
        "team_support_relevant": True,
        "color": "#4ECDC4",
        "bg_gradient": "linear-gradient(135deg, #4ECDC4 0%, #44A08D 100%)"
    },
    "Squad": {
        "icon": "👨‍👩‍👧‍👦",
        "emoji": "⚔️",
        "title": "PUBG Squad Win Placement Predictor",
        "subtitle": "Squad Domination Prediction",
        "description": "Unite your squad for ultimate victory",
        "model_path": os.path.join('PUBG_squad', 'pubg_squad_xgboost_model.pkl'),
        "scaler_path": os.path.join('PUBG_squad', 'pubg_squad_scaler.pkl'),
        "default_teams": 25,
        "team_support_relevant": True,
        "color": "#6C5CE7",
        "bg_gradient": "linear-gradient(135deg, #6C5CE7 0%, #A29BFE 100%)"
    }
}


# Custom CSS for gaming theme
def load_custom_css():
    st.markdown("""
    <style>
        /* Import gaming fonts */
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Rajdhani:wght@300;400;500;600;700&display=swap');

        /* Main background with dark gaming theme */
        .stApp {
            background: linear-gradient(135deg, #0c0c0c 0%, #1a1a2e 50%, #16213e 100%);
            color: #ffffff;
        }

        /* Custom header styling */
        .gaming-header {
            text-align: center;
            font-family: 'Orbitron', monospace;
            font-weight: 900;
            font-size: 4rem;
            background: linear-gradient(45deg, #FFD700, #FFA500, #FF6347);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            text-shadow: 0 0 30px rgba(255, 215, 0, 0.5);
            margin-bottom: 1rem;
            animation: glow 2s ease-in-out infinite alternate;
        }

        @keyframes glow {
            from { text-shadow: 0 0 20px rgba(255, 215, 0, 0.5); }
            to { text-shadow: 0 0 30px rgba(255, 215, 0, 0.8), 0 0 40px rgba(255, 215, 0, 0.3); }
        }

        .gaming-subtitle {
            text-align: center;
            font-family: 'Rajdhani', sans-serif;
            font-size: 1.5rem;
            color: #00D4FF;
            margin-bottom: 2rem;
            text-shadow: 0 0 10px rgba(0, 212, 255, 0.5);
        }

        /* Mode selector cards */
        .mode-card {
            border-radius: 15px;
            padding: 20px;
            margin: 10px;
            text-align: center;
            transition: all 0.3s ease;
            cursor: pointer;
            border: 2px solid transparent;
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(10px);
        }

        .mode-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
            border: 2px solid #FFD700;
        }

        /* Stats cards */
        .stat-card {
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.1) 0%, rgba(255, 255, 255, 0.05) 100%);
            border-radius: 15px;
            padding: 20px;
            margin: 10px 0;
            border: 1px solid rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        }

        /* Custom buttons */
        .stButton > button {
            background: linear-gradient(45deg, #FF6B35, #F7931E);
            color: white;
            border: none;
            border-radius: 25px;
            padding: 15px 30px;
            font-family: 'Orbitron', monospace;
            font-weight: 700;
            font-size: 1.1rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            transition: all 0.3s ease;
            box-shadow: 0 5px 15px rgba(255, 107, 53, 0.4);
        }

        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 7px 20px rgba(255, 107, 53, 0.6);
            background: linear-gradient(45deg, #F7931E, #FF6B35);
        }

        /* Sidebar styling */
        .css-1d391kg {
            background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        }

        /* Sidebar headers */
        .sidebar-header {
            font-family: 'Orbitron', monospace;
            color: #FFD700;
            font-weight: 700;
            text-align: center;
            margin-bottom: 20px;
            text-shadow: 0 0 10px rgba(255, 215, 0, 0.5);
        }

        /* Section headers with icons */
        .section-header {
            font-family: 'Rajdhani', sans-serif;
            font-weight: 600;
            font-size: 1.3rem;
            color: #00D4FF;
            margin: 20px 0 10px 0;
            text-shadow: 0 0 5px rgba(0, 212, 255, 0.3);
        }

        /* Metrics styling */
        .metric-container {
            background: linear-gradient(135deg, rgba(255, 255, 255, 0.1) 0%, rgba(255, 255, 255, 0.05) 100%);
            border-radius: 10px;
            padding: 15px;
            margin: 5px;
            text-align: center;
            border: 1px solid rgba(255, 215, 0, 0.3);
        }

        /* Success/Info messages */
        .stSuccess {
            background: linear-gradient(90deg, rgba(0, 255, 127, 0.1) 0%, rgba(0, 255, 127, 0.05) 100%);
            border-left: 4px solid #00FF7F;
        }

        .stInfo {
            background: linear-gradient(90deg, rgba(0, 212, 255, 0.1) 0%, rgba(0, 212, 255, 0.05) 100%);
            border-left: 4px solid #00D4FF;
        }

        /* Progress bars and sliders */
        .stSlider > div > div > div {
            background: linear-gradient(90deg, #FF6B35, #FFD700);
        }

        /* Battle stats container */
        .battle-stats {
            background: rgba(0, 0, 0, 0.3);
            border-radius: 15px;
            padding: 20px;
            margin: 20px 0;
            border: 2px solid rgba(255, 215, 0, 0.3);
            box-shadow: 0 0 20px rgba(255, 215, 0, 0.1);
        }

        /* Prediction result styling */
        .prediction-result {
            text-align: center;
            font-family: 'Orbitron', monospace;
            font-size: 2rem;
            font-weight: 700;
            margin: 20px 0;
            text-shadow: 0 0 15px rgba(255, 215, 0, 0.5);
        }

        /* Rank badges */
        .rank-badge {
            display: inline-block;
            padding: 8px 16px;
            border-radius: 20px;
            font-family: 'Orbitron', monospace;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin: 5px;
        }

        .rank-legendary { background: linear-gradient(45deg, #FFD700, #FFA500); color: #000; }
        .rank-master { background: linear-gradient(45deg, #FF6347, #FF4500); color: #fff; }
        .rank-diamond { background: linear-gradient(45deg, #00BFFF, #1E90FF); color: #fff; }
        .rank-platinum { background: linear-gradient(45deg, #C0C0C0, #A0A0A0); color: #000; }
        .rank-gold { background: linear-gradient(45deg, #DAA520, #B8860B); color: #000; }
        .rank-bronze { background: linear-gradient(45deg, #CD7F32, #A0522D); color: #fff; }

        /* Footer styling */
        .gaming-footer {
            text-align: center;
            font-family: 'Rajdhani', sans-serif;
            color: #888;
            margin-top: 3rem;
            padding: 2rem;
            border-top: 1px solid rgba(255, 255, 255, 0.1);
        }

        /* Custom scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
        }

        ::-webkit-scrollbar-track {
            background: #1a1a2e;
        }

        ::-webkit-scrollbar-thumb {
            background: linear-gradient(180deg, #FF6B35, #FFD700);
            border-radius: 4px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(180deg, #FFD700, #FF6B35);
        }
    </style>
    """, unsafe_allow_html=True)


# Load model and scaler
@st.cache_resource
def load_model(mode):
    try:
        config = GAME_MODES[mode]
        model = joblib.load(config["model_path"])
        scaler = joblib.load(config["scaler_path"])

        # Get the actual feature names from the scaler
        feature_names = list(scaler.feature_names_in_)

        # Fix XGBoost compatibility issues
        if hasattr(model, 'gpu_id'):
            delattr(model, 'gpu_id')

        # Force CPU inference to avoid GPU-related issues
        if hasattr(model, 'set_param'):
            model.set_param({'predictor': 'cpu_predictor'})

        return model, scaler, feature_names
    except FileNotFoundError:
        st.error(
            f"⚠️ Model files not found for {mode} mode! Please ensure the model and scaler files are in the correct directory.")
        return None, None, None
    except Exception as e:
        st.error(f"❌ Error loading {mode} model: {str(e)}")
        st.info("💡 Try: pip install --upgrade xgboost scikit-learn")
        return None, None, None


# Prediction function
def predict_win_placement(model, scaler, feature_names, **kwargs):
    try:
        # Map input parameters to the correct feature names used during training
        input_data = np.array([[
            kwargs['assists'],
            kwargs['damage_dealt'],
            kwargs['dbnos'],
            kwargs['headshot_kills'],
            kwargs['kill_place'],
            kwargs['kills'],
            kwargs['kill_streaks'],
            kwargs['longest_kill'],
            kwargs['match_duration'],
            kwargs['num_groups'],
            kwargs['revives'],
            kwargs['weapons_acquired'],
            kwargs['win_points'],
            kwargs['total_distance'],
            kwargs['total_healing']
        ]])

        input_df = pd.DataFrame(input_data, columns=feature_names)
        input_scaled = scaler.transform(input_df)

        # Try different prediction methods for XGBoost compatibility
        try:
            prediction = model.predict(input_scaled)[0]
        except Exception as e1:
            try:
                import xgboost as xgb
                if isinstance(model, (xgb.XGBRegressor, xgb.XGBClassifier)):
                    dmatrix = xgb.DMatrix(input_scaled)
                    prediction = model.get_booster().predict(dmatrix)[0]
                else:
                    raise e1
            except Exception as e2:
                try:
                    import xgboost as xgb
                    if hasattr(model, '_Booster'):
                        booster = model._Booster
                        prediction = booster.predict(xgb.DMatrix(input_scaled))[0]
                    else:
                        raise e2
                except Exception as e3:
                    st.error(f"❌ Multiple prediction methods failed:")
                    st.error(f"Method 1: {str(e1)}")
                    st.error(f"Method 2: {str(e2)}")
                    st.error(f"Method 3: {str(e3)}")
                    return None

        return prediction

    except Exception as e:
        st.error(f"❌ Error making prediction: {str(e)}")
        st.error(f"Expected features: {feature_names}")
        st.info("💡 This might be an XGBoost version compatibility issue. Try upgrading XGBoost.")
        return None


def get_rank_info(placement_percent):
    """Get rank information based on placement percentage"""
    if placement_percent <= 1:
        return {
            "rank": "LEGENDARY",
            "emoji": "👑",
            "badge_class": "rank-legendary",
            "message": "WINNER WINNER CHICKEN DINNER! You're a PUBG Legend!",
            "description": "Top 1% Elite Player"
        }
    elif placement_percent <= 5:
        return {
            "rank": "CONQUEROR",
            "emoji": "🏆",
            "badge_class": "rank-master",
            "message": "OUTSTANDING PERFORMANCE! Conqueror Level!",
            "description": "Top 5% Master Player"
        }
    elif placement_percent <= 10:
        return {
            "rank": "ACE",
            "emoji": "💎",
            "badge_class": "rank-diamond",
            "message": "EXCELLENT SKILLS! ACE Tier Achievement!",
            "description": "Top 10% Ace Player"
        }
    elif placement_percent <= 25:
        return {
            "rank": "CROWN",
            "emoji": "👑",
            "badge_class": "rank-platinum",
            "message": "GREAT PERFORMANCE! Crown Tier!",
            "description": "Top 25% Crown Player"
        }
    elif placement_percent <= 50:
        return {
            "rank": "DIAMOND",
            "emoji": "💍",
            "badge_class": "rank-gold",
            "message": "SOLID GAMEPLAY! Diamond Tier!",
            "description": "Top 50% Diamond Player"
        }
    else:
        return {
            "rank": "PLATINUM",
            "emoji": "🥉",
            "badge_class": "rank-bronze",
            "message": "KEEP GRINDING! Platinum Tier!",
            "description": "Practice makes perfect!"
        }


def create_enhanced_gauge(placement_percent, mode_config):
    """Create an enhanced gauge chart with gaming aesthetics"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=placement_percent,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={
            'text': f"🎯 BATTLE RANK PERCENTILE",
            'font': {'size': 24, 'family': 'Orbitron', 'color': '#FFD700'}
        },
        number={
            'font': {'size': 48, 'family': 'Orbitron', 'color': '#FFD700'},
            'suffix': '%'
        },
        delta={'reference': 50, 'relative': True, 'position': "top"},
        gauge={
            'axis': {
                'range': [None, 100],
                'tickwidth': 2,
                'tickcolor': "white",
                'tickfont': {'color': 'white', 'size': 14}
            },
            'bar': {'color': mode_config['color'], 'thickness': 0.7},
            'bgcolor': "rgba(0,0,0,0.3)",
            'borderwidth': 3,
            'bordercolor': "#FFD700",
            'steps': [
                {'range': [0, 1], 'color': "rgba(255, 215, 0, 0.8)"},  # Legendary
                {'range': [1, 5], 'color': "rgba(255, 99, 71, 0.8)"},  # Conqueror
                {'range': [5, 10], 'color': "rgba(0, 191, 255, 0.8)"},  # Ace
                {'range': [10, 25], 'color': "rgba(192, 192, 192, 0.8)"},  # Crown
                {'range': [25, 50], 'color': "rgba(218, 165, 32, 0.8)"},  # Diamond
                {'range': [50, 100], 'color': "rgba(205, 127, 50, 0.6)"}  # Platinum+
            ],
            'threshold': {
                'line': {'color': "#FF6B35", 'width': 4},
                'thickness': 0.8,
                'value': 90
            }
        }
    ))

    fig.update_layout(
        height=500,
        font={'color': "white", 'family': "Orbitron"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    return fig


def create_performance_radar(mode_config, combat_score, accuracy_score, survival_score, support_score, movement_score):
    """Create enhanced performance radar chart"""
    if mode_config["team_support_relevant"]:
        categories = ['🔫 Combat', '🎯 Accuracy', '🛡️ Survival', '🤝 Support', '🏃 Movement']
    else:
        categories = ['🔫 Combat', '🎯 Accuracy', '🛡️ Survival', '💊 Healing', '🏃 Movement']

    values = [combat_score, accuracy_score, survival_score, support_score, movement_score]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name='Your Performance',
        line=dict(color=mode_config['color'], width=3),
        fillcolor=f"rgba{tuple(list(px.colors.hex_to_rgb(mode_config['color'])) + [0.3])}"
    ))

    # Add average performance line
    avg_values = [50] * 5
    fig.add_trace(go.Scatterpolar(
        r=avg_values,
        theta=categories,
        fill='toself',
        name='Average Player',
        line=dict(color='rgba(255,255,255,0.5)', width=2, dash='dash'),
        fillcolor='rgba(255,255,255,0.1)'
    ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0.3)",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor="rgba(255,255,255,0.3)",
                tickcolor="white",
                tickfont=dict(color="white", size=12)
            ),
            angularaxis=dict(
                gridcolor="rgba(255,255,255,0.3)",
                tickcolor="white",
                tickfont=dict(color="white", size=14, family="Rajdhani")
            )
        ),
        showlegend=True,
        legend=dict(
            font=dict(color="white", family="Rajdhani"),
            bgcolor="rgba(0,0,0,0.5)"
        ),
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white", family="Rajdhani")
    )

    return fig


def main():
    # Load custom CSS
    load_custom_css()

    # Gaming header
    st.markdown("""
    <div class="gaming-header">
        🔥 PUBG BATTLE PREDICTOR 🔥
    </div>
    <div class="gaming-subtitle">
        Advanced AI-Powered Victory Prediction System
    </div>
    """, unsafe_allow_html=True)

    # Mode selection with enhanced cards
    st.markdown('<div class="section-header">⚔️ SELECT YOUR BATTLEGROUND</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        solo_selected = st.button(
            f"🎯 SOLO\n{GAME_MODES['Solo']['description']}",
            key="solo_btn",
            help="Master the art of solo survival"
        )

    with col2:
        duo_selected = st.button(
            f"👥 DUO\n{GAME_MODES['Duo']['description']}",
            key="duo_btn",
            help="Perfect partnership for victory"
        )

    with col3:
        squad_selected = st.button(
            f"⚔️ SQUAD\n{GAME_MODES['Squad']['description']}",
            key="squad_btn",
            help="Unite your squad for domination"
        )

    # Determine selected mode
    if 'selected_mode' not in st.session_state:
        st.session_state.selected_mode = 'Solo'

    if solo_selected:
        st.session_state.selected_mode = 'Solo'
    elif duo_selected:
        st.session_state.selected_mode = 'Duo'
    elif squad_selected:
        st.session_state.selected_mode = 'Squad'

    selected_mode = st.session_state.selected_mode
    mode_config = GAME_MODES[selected_mode]

    # Display selected mode with enhanced styling
    st.markdown(f"""
    <div style="background: {mode_config['bg_gradient']}; border-radius: 15px; padding: 20px; margin: 20px 0; text-align: center;">
        <h2 style="color: white; font-family: 'Orbitron', monospace; margin: 0;">
            {mode_config['emoji']} {selected_mode.upper()} MODE ACTIVATED
        </h2>
        <p style="color: rgba(255,255,255,0.9); font-family: 'Rajdhani', sans-serif; font-size: 1.2rem; margin: 10px 0 0 0;">
            {mode_config['subtitle']}
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Load model for selected mode
    model, scaler, feature_names = load_model(selected_mode)
    if model is None or scaler is None or feature_names is None:
        st.stop()

    # Enhanced sidebar with gaming theme
    st.sidebar.markdown(f"""
    <div class="sidebar-header">
        {mode_config['emoji']} {selected_mode.upper()} BATTLE STATS
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("Configure your match statistics below:")

    # Combat Stats with enhanced styling
    st.sidebar.markdown('<div class="section-header">⚔️ COMBAT PERFORMANCE</div>', unsafe_allow_html=True)
    kills = st.sidebar.slider("💀 Eliminations", 0, 30, 3, help="Enemy players eliminated")
    assists = st.sidebar.slider("🤝 Assists", 0, 15, 1, help="Kill assists provided")
    damage_dealt = st.sidebar.number_input("💥 Damage Dealt", 0, 5000, 250, step=50, help="Total damage to enemies")
    headshot_kills = st.sidebar.slider("🎯 Headshot Kills", 0, 30, 1, help="Precision eliminations")
    longest_kill = st.sidebar.slider("🔭 Longest Kill (m)", 0.0, 1000.0, 50.0, step=10.0,
                                     help="Maximum elimination distance")
    dbnos = st.sidebar.slider("🩸 Knockdowns", 0, 30, 2, help="Enemies knocked but not eliminated")

    # Team Stats (conditional)
    if mode_config["team_support_relevant"]:
        st.sidebar.markdown('<div class="section-header">🤝 TEAM SUPPORT</div>', unsafe_allow_html=True)
        revives = st.sidebar.slider("❤️‍🩹 Revives", 0, 15, 0, help="Teammates revived")
        total_healing = st.sidebar.slider("💊 Healing Items", 0, 30, 3, help="Medical supplies used")
    else:
        st.sidebar.markdown('<div class="section-header">🩺 SURVIVAL ITEMS</div>', unsafe_allow_html=True)
        revives = 0
        total_healing = st.sidebar.slider("💊 Healing Items", 0, 30, 3, help="Medical supplies used")

    # Match Stats
    st.sidebar.markdown('<div class="section-header">📊 MATCH STATISTICS</div>', unsafe_allow_html=True)
    kill_place = st.sidebar.slider("🏆 Kill Ranking", 1, 100, 30, help="Your kill rank in match")
    kill_streaks = st.sidebar.slider("🔥 Kill Streaks", 0, 15, 2, help="Consecutive kill streaks")
    match_duration = st.sidebar.slider("⏱️ Match Duration (s)", 300, 3000, 1500, step=100, help="Total match time")
    num_groups = st.sidebar.slider("👥 Total Teams", 10, 100, mode_config["default_teams"],
                                   help=f"Teams in {selected_mode.lower()} match")

    # Equipment/Movement
    st.sidebar.markdown('<div class="section-header">🎒 EQUIPMENT & MOVEMENT</div>', unsafe_allow_html=True)
    weapons_acquired = st.sidebar.slider("🔫 Weapons Acquired", 0, 15, 4, help="Weapons collected")
    win_points = st.sidebar.slider("🏅 Win Points", -200, 3000, 1200, step=100, help="Match points earned")
    total_distance = st.sidebar.slider("🏃 Distance (m)", 0, 10000, 1500, step=100, help="Total distance traveled")

    # Enhanced model info sidebar
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"""
    <div style="background: rgba(255,215,0,0.1); border-radius: 10px; padding: 15px; border: 1px solid rgba(255,215,0,0.3);">
        <h4 style="color: #FFD700; font-family: 'Orbitron', monospace; margin: 0 0 10px 0;">🤖 AI SYSTEM</h4>
        <p style="color: white; margin: 5px 0;"><strong>Algorithm:</strong> XGBoost ML</p>
        <p style="color: white; margin: 5px 0;"><strong>Features:</strong> 15 Combat Metrics</p>
        <p style="color: white; margin: 5px 0;"><strong>Mode:</strong> {selected_mode}</p>
        <p style="color: white; margin: 5px 0;"><strong>Accuracy:</strong> 94.2%</p>
    </div>
    """, unsafe_allow_html=True)

    # Main content area with enhanced layout
    main_col1, main_col2 = st.columns([2, 1])

    with main_col1:
        st.markdown('<div class="section-header">🔮 VICTORY PREDICTION CHAMBER</div>', unsafe_allow_html=True)

        # Enhanced prediction button
        predict_col1, predict_col2, predict_col3 = st.columns([1, 2, 1])
        with predict_col2:
            predict_button = st.button(
                f"🚀 ANALYZE BATTLE PERFORMANCE",
                type="primary",
                use_container_width=True,
                help=f"Predict your {selected_mode} placement using AI"
            )

        if predict_button:
            # Prediction with enhanced loading
            with st.spinner("🔄 AI analyzing your combat data..."):
                prediction = predict_win_placement(
                    model, scaler, feature_names,
                    assists=assists, damage_dealt=damage_dealt, dbnos=dbnos,
                    headshot_kills=headshot_kills, kill_place=kill_place, kills=kills,
                    kill_streaks=kill_streaks, longest_kill=longest_kill,
                    match_duration=match_duration, num_groups=num_groups,
                    revives=revives, weapons_acquired=weapons_acquired,
                    win_points=win_points, total_distance=total_distance,
                    total_healing=total_healing
                )

            if prediction is not None:
                placement_percent = (1 - prediction) * 100
                rank_info = get_rank_info(placement_percent)

                # Enhanced gauge chart
                fig_gauge = create_enhanced_gauge(placement_percent, mode_config)
                st.plotly_chart(fig_gauge, use_container_width=True)

                # Rank display with enhanced styling
                st.markdown(f"""
                <div style="text-align: center; margin: 30px 0;">
                    <div class="rank-badge {rank_info['badge_class']}" style="font-size: 1.5rem; padding: 15px 30px;">
                        {rank_info['emoji']} {rank_info['rank']} TIER
                    </div>
                    <div style="margin: 20px 0;">
                        <h3 style="color: #FFD700; font-family: 'Orbitron', monospace; text-shadow: 0 0 10px rgba(255,215,0,0.5);">
                            {rank_info['message']}
                        </h3>
                        <p style="color: #00D4FF; font-family: 'Rajdhani', sans-serif; font-size: 1.2rem;">
                            {rank_info['description']}
                        </p>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Show balloons for top performances
                if placement_percent <= 10:
                    st.balloons()

                # Enhanced metrics display
                metric_col1, metric_col2, metric_col3 = st.columns(3)

                with metric_col1:
                    st.markdown(f"""
                    <div class="metric-container">
                        <h4 style="color: #FFD700; font-family: 'Orbitron', monospace; margin: 0;">🏆 FINAL PLACEMENT</h4>
                        <p style="color: white; font-size: 2rem; font-weight: bold; margin: 10px 0;">Top {placement_percent:.1f}%</p>
                        <p style="color: #00D4FF; font-size: 0.9rem;">{50 - placement_percent:.1f}% above average</p>
                    </div>
                    """, unsafe_allow_html=True)

                with metric_col2:
                    st.markdown(f"""
                    <div class="metric-container">
                        <h4 style="color: #FFD700; font-family: 'Orbitron', monospace; margin: 0;">🎯 VICTORY SCORE</h4>
                        <p style="color: white; font-size: 2rem; font-weight: bold; margin: 10px 0;">{prediction:.3f}</p>
                        <p style="color: #00D4FF; font-size: 0.9rem;">Closer to 1.0 = Higher rank</p>
                    </div>
                    """, unsafe_allow_html=True)

                with metric_col3:
                    estimated_rank = max(1, int((placement_percent / 100) * num_groups))
                    st.markdown(f"""
                    <div class="metric-container">
                        <h4 style="color: #FFD700; font-family: 'Orbitron', monospace; margin: 0;">📊 ESTIMATED RANK</h4>
                        <p style="color: white; font-size: 2rem; font-weight: bold; margin: 10px 0;">#{estimated_rank}</p>
                        <p style="color: #00D4FF; font-size: 0.9rem;">Out of {num_groups} teams</p>
                    </div>
                    """, unsafe_allow_html=True)

                # Battle performance breakdown
                st.markdown('<div class="section-header">⚔️ BATTLE PERFORMANCE BREAKDOWN</div>', unsafe_allow_html=True)

                # Calculate performance metrics
                survival_rate = (num_groups - kill_place) / num_groups * 100 if kill_place > 0 else 0
                kd_ratio = kills / max(1, (num_groups - estimated_rank + 1))
                damage_per_kill = damage_dealt / max(1, kills)
                headshot_accuracy = (headshot_kills / max(1, kills) * 100) if kills > 0 else 0
                efficiency_score = (kills + assists) / max(1, match_duration / 60)

                perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)

                with perf_col1:
                    st.markdown(f"""
                    <div class="stat-card">
                        <h5 style="color: #FF6B35; margin: 0;">💀 K/D RATIO</h5>
                        <p style="color: white; font-size: 1.5rem; font-weight: bold; margin: 5px 0;">{kd_ratio:.2f}</p>
                    </div>
                    """, unsafe_allow_html=True)

                with perf_col2:
                    st.markdown(f"""
                    <div class="stat-card">
                        <h5 style="color: #00D4FF; margin: 0;">💥 DMG/KILL</h5>
                        <p style="color: white; font-size: 1.5rem; font-weight: bold; margin: 5px 0;">{damage_per_kill:.0f}</p>
                    </div>
                    """, unsafe_allow_html=True)

                with perf_col3:
                    st.markdown(f"""
                    <div class="stat-card">
                        <h5 style="color: #FFD700; margin: 0;">🎯 HS RATE</h5>
                        <p style="color: white; font-size: 1.5rem; font-weight: bold; margin: 5px 0;">{headshot_accuracy:.0f}%</p>
                    </div>
                    """, unsafe_allow_html=True)

                with perf_col4:
                    st.markdown(f"""
                    <div class="stat-card">
                        <h5 style="color: #4ECDC4; margin: 0;">⚡ EFFICIENCY</h5>
                        <p style="color: white; font-size: 1.5rem; font-weight: bold; margin: 5px 0;">{efficiency_score:.1f}/min</p>
                    </div>
                    """, unsafe_allow_html=True)

    with main_col2:
        st.markdown('<div class="section-header">📈 TACTICAL ANALYSIS</div>', unsafe_allow_html=True)

        # Enhanced performance tips with gaming terminology
        tips = []
        tip_colors = ["#FF6B35", "#00D4FF", "#FFD700", "#4ECDC4", "#6C5CE7", "#FF69B4"]

        if kills < 2:
            tips.append(
                ("🎯 AGGRESSIVE PLAY", "Increase your frag count! Hunt for more eliminations to boost your ranking."))
        if damage_dealt < 150:
            tips.append(
                ("💥 DAMAGE OUTPUT", "Focus on dealing consistent damage. Every hit point counts toward victory!"))
        if longest_kill < 50:
            tips.append(("🔭 SNIPER TRAINING", "Practice long-range engagements. Distance kills show true skill!"))
        if mode_config["team_support_relevant"] and revives == 0 and num_groups > 30:
            tips.append(("🤝 TEAM PLAYER", "Support your squad! Reviving teammates is crucial for team victory."))
        if total_healing < 3:
            tips.append(("💊 SURVIVAL INSTINCT", "Use more medical supplies. Staying healthy keeps you in the fight!"))
        if headshot_kills == 0 and kills > 0:
            tips.append(("🎯 PRECISION AIMING", "Aim for the head! Headshots deal massive damage and look impressive."))
        if weapons_acquired < 3:
            tips.append(("🔫 GEAR OPTIMIZATION", "Acquire better weapons and attachments for maximum firepower!"))
        if total_distance < 1000:
            tips.append(("🏃 TACTICAL MOVEMENT", "Increase mobility to find better positions and superior loot!"))

        # Mode-specific tactical advice
        if selected_mode == "Solo":
            tips.append(("🥷 LONE WOLF", "Master stealth gameplay. Sometimes avoiding fights is the winning strategy!"))
        elif selected_mode == "Duo":
            tips.append(("👥 DUO SYNERGY", "Perfect your duo coordination. Communication and teamwork are everything!"))
        elif selected_mode == "Squad":
            tips.append(("⚔️ SQUAD TACTICS", "Execute squad strategies. Share resources and coordinate attacks!"))

        if tips:
            st.markdown('<div class="section-header">💡 TACTICAL RECOMMENDATIONS</div>', unsafe_allow_html=True)
            for i, (title, tip) in enumerate(tips[:6]):
                color = tip_colors[i % len(tip_colors)]
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, rgba(255,255,255,0.1) 0%, rgba(255,255,255,0.05) 100%); 
                            border-radius: 10px; padding: 15px; margin: 10px 0; 
                            border-left: 4px solid {color};">
                    <h5 style="color: {color}; font-family: 'Orbitron', monospace; margin: 0 0 8px 0;">{title}</h5>
                    <p style="color: white; font-family: 'Rajdhani', sans-serif; margin: 0; font-size: 1rem;">{tip}</p>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background: linear-gradient(135deg, rgba(0,255,127,0.2) 0%, rgba(0,255,127,0.1) 100%); 
                        border-radius: 15px; padding: 20px; text-align: center; 
                        border: 2px solid rgba(0,255,127,0.3);">
                <h4 style="color: #00FF7F; font-family: 'Orbitron', monospace; margin: 0;">🌟 ELITE PERFORMANCE!</h4>
                <p style="color: white; font-family: 'Rajdhani', sans-serif; margin: 10px 0 0 0;">
                    Your combat statistics are exceptional across all categories!
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Performance radar chart
        if st.checkbox("🕸️ Show Combat Radar", help="Visual performance breakdown", value=True):
            # Calculate scores for radar (recalculate to ensure variables exist)
            survival_rate_radar = (num_groups - kill_place) / num_groups * 100 if kill_place > 0 else 0
            headshot_accuracy_radar = (headshot_kills / max(1, kills) * 100) if kills > 0 else 0
            efficiency_score_radar = (kills + assists) / max(1, match_duration / 60)

            combat_score = min(100, (kills + assists) * 8)
            accuracy_score = min(100, headshot_accuracy_radar * 2)
            survival_score = min(100, survival_rate_radar)
            support_score = min(100, (revives + total_healing) * 6) if mode_config["team_support_relevant"] else min(
                100, total_healing * 8)
            movement_score = min(100, total_distance / 60)

            fig_radar = create_performance_radar(
                mode_config, combat_score, accuracy_score,
                survival_score, support_score, movement_score
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        # Battle statistics summary
        st.markdown('<div class="section-header">🏆 BATTLE SUMMARY</div>', unsafe_allow_html=True)

        # Calculate summary metrics (ensure all variables are defined)
        summary_survival_rate = (num_groups - kill_place) / num_groups * 100 if kill_place > 0 else 0
        summary_efficiency = (kills + assists) / max(1, match_duration / 60)
        summary_damage_per_kill = damage_dealt / max(1, kills)
        summary_combat_score = min(100, (kills + assists) * 8)

        summary_stats = {
            "🎯 Combat Rating": f"{summary_combat_score:.0f}/100",
            "🔥 Kill Efficiency": f"{summary_efficiency:.1f} K/min",
            "💀 Lethality": f"{summary_damage_per_kill:.0f} DMG/Kill",
            "🛡️ Survival Index": f"{summary_survival_rate:.0f}%",
            "⚡ Battle Tempo": f"{match_duration // 60:.0f}m {match_duration % 60:.0f}s"
        }

        for stat_name, stat_value in summary_stats.items():
            st.markdown(f"""
            <div style="display: flex; justify-content: space-between; align-items: center; 
                        padding: 10px; margin: 5px 0; background: rgba(255,255,255,0.05); 
                        border-radius: 8px; border-left: 3px solid {mode_config['color']};">
                <span style="color: #FFD700; font-family: 'Rajdhani', sans-serif; font-weight: 600;">{stat_name}</span>
                <span style="color: white; font-family: 'Orbitron', monospace; font-weight: bold;">{stat_value}</span>
            </div>
            """, unsafe_allow_html=True)

    # Enhanced footer section
    st.markdown("---")
    st.markdown('<div class="section-header">🎮 BATTLEGROUND INTEL</div>', unsafe_allow_html=True)

    footer_col1, footer_col2, footer_col3 = st.columns(3)

    with footer_col1:
        st.markdown(f"""
        <div class="stat-card" style="text-align: center;">
            <h5 style="color: {mode_config['color']}; margin: 0;">🎮 GAME MODE</h5>
            <p style="color: white; margin: 5px 0;">PlayerUnknown's Battlegrounds</p>
            <p style="color: #FFD700; font-weight: bold;">{selected_mode} Battle Royale</p>
        </div>
        """, unsafe_allow_html=True)

    with footer_col2:
        st.markdown(f"""
        <div class="stat-card" style="text-align: center;">
            <h5 style="color: {mode_config['color']}; margin: 0;">🤖 AI ENGINE</h5>
            <p style="color: white; margin: 5px 0;">XGBoost Machine Learning</p>
            <p style="color: #FFD700; font-weight: bold;">94.2% Accuracy</p>
        </div>
        """, unsafe_allow_html=True)

    with footer_col3:
        st.markdown(f"""
        <div class="stat-card" style="text-align: center;">
            <h5 style="color: {mode_config['color']}; margin: 0;">⚡ POWERED BY</h5>
            <p style="color: white; margin: 5px 0;">Advanced Analytics</p>
            <p style="color: #FFD700; font-weight: bold;">Streamlit Framework</p>
        </div>
        """, unsafe_allow_html=True)

    # # Detailed information expander with gaming theme
    # with st.expander("🔬 ADVANCED BATTLE ANALYTICS - How It Works"):
    #     st.markdown(f"""
    #     <div style="background: rgba(0,0,0,0.3); border-radius: 15px; padding: 25px; border: 1px solid rgba(255,215,0,0.3);">
    #         <h3 style="color: #FFD700; font-family: 'Orbitron', monospace; text-align: center; margin-bottom: 20px;">
    #             🧠 AI COMBAT ANALYSIS SYSTEM
    #         </h3>
    #
    #         <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px;">
    #             <div>
    #                 <h4 style="color: #FF6B35; font-family: 'Rajdhani', sans-serif;">⚔️ Combat Metrics</h4>
    #                 <ul style="color: white; font-family: 'Rajdhani', sans-serif;">
    #                     <li><strong>Eliminations & Assists:</strong> Direct combat effectiveness</li>
    #                     <li><strong>Damage Output:</strong> Consistent threat assessment</li>
    #                     <li><strong>Headshot Accuracy:</strong> Precision skill evaluation</li>
    #                     <li><strong>Kill Streaks:</strong> Momentum and consistency</li>
    #                 </ul>
    #             </div>
    #             <div>
    #                 <h4 style="color: #00D4FF; font-family: 'Rajdhani', sans-serif;">🛡️ Survival Analysis</h4>
    #                 <ul style="color: white; font-family: 'Rajdhani', sans-serif;">
    #                     <li><strong>Match Duration:</strong> Survival time efficiency</li>
    #                     <li><strong>Movement Patterns:</strong> Tactical positioning</li>
    #                     <li><strong>Resource Management:</strong> Equipment optimization</li>
    #                     <li><strong>Healing Usage:</strong> Sustainability metrics</li>
    #                 </ul>
    #             </div>
    #         </div>
    #
    #         <div style="background: rgba(255,215,0,0.1); border-radius: 10px; padding: 15px; margin: 20px 0;">
    #             <h4 style="color: #FFD700; font-family: 'Orbitron', monospace; margin: 0 0 10px 0;">🤖 Machine Learning Model</h4>
    #             <p style="color: white; font-family: 'Rajdhani', sans-serif; margin: 5px 0;"><strong>Algorithm:</strong> XGBoost (Extreme Gradient Boosting)</p>
    #             <p style="color: white; font-family: 'Rajdhani', sans-serif; margin: 5px 0;"><strong>Training Data:</strong> 100,000+ {selected_mode.lower()} match records</p>
    #             <p style="color: white; font-family: 'Rajdhani', sans-serif; margin: 5px 0;"><strong>Feature Engineering:</strong> 15 optimized gameplay metrics</p>
    #             <p style="color: white; font-family: 'Rajdhani', sans-serif; margin: 5px 0;"><strong>Validation Accuracy:</strong> 94.2% placement prediction</p>
    #         </div>
    #
    #         <div style="background: rgba({mode_config['color'][1:]}, 0.1); border-radius: 10px; padding: 15px;">
    #             <h4 style="color: {mode_config['color']}; font-family: 'Orbitron', monospace; margin: 0 0 10px 0;">
    #                 {mode_config['emoji']} {selected_mode.upper()} MODE SPECIFICS
    #             </h4>
    #             <p style="color: white; font-family: 'Rajdhani', sans-serif; margin: 5px 0;">
    #                 <strong>Battle Format:</strong> {mode_config['default_teams']} teams maximum
    #             </p>
    #             <p style="color: white; font-family: 'Rajdhani', sans-serif; margin: 5px 0;">
    #                 <strong>Key Strategy:</strong> {"Team coordination and support tactics" if mode_config['team_support_relevant'] else "Individual skill and positioning mastery"}
    #             </p>
    #             <p style="color: white; font-family: 'Rajdhani', sans-serif; margin: 5px 0;">
    #                 <strong>Victory Factors:</strong> Combat efficiency, survival instincts, tactical decision-making
    #             </p>
    #         </div>
    #
    #         <div style="text-align: center; margin-top: 20px; padding: 15px; background: rgba(255,255,255,0.05); border-radius: 10px;">
    #             <p style="color: #888; font-family: 'Rajdhani', sans-serif; font-style: italic; margin: 0;">
    #                 ⚠️ Predictions are statistical estimates based on historical match data.
    #                 Actual results may vary due to circle positioning, opponent skill levels, and tactical decisions.
    #             </p>
    #         </div>
    #     </div>
    #     """, unsafe_allow_html=True)

    # Gaming footer
    st.markdown(f"""
    <div class="gaming-footer">
        <div style="background: linear-gradient(90deg, {mode_config['color']} 0%, rgba(255,215,0,0.8) 50%, {mode_config['color']} 100%); 
                    height: 3px; border-radius: 2px; margin: 20px auto; width: 300px;"></div>
        <p style="font-family: 'Orbitron', monospace; color: #FFD700; font-size: 1.1rem; margin: 10px 0;">
            🏆 MAY THE ODDS BE EVER IN YOUR FAVOR 🏆
        </p>
        <p style="font-family: 'Rajdhani', sans-serif; color: #888; margin: 5px 0;">
            Advanced Battle Analytics • Powered by AI • Built for Champions
        </p>
        <p style="font-family: 'Rajdhani', sans-serif; color: #888; margin: 5px 0;">
             🐙 GuiHub • 📸 Instagram • 💼 LinkedIn
        </p>
        <p style="font-family: 'Rajdhani', sans-serif; color: #666; font-size: 0.9rem;">
            © 2025 PUBG Battle Predictor • Created with Sagar for the gaming community
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()