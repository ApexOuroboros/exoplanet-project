import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

st.set_page_config(page_title="Exoplanet Habitability Predictor", page_icon="🪐", layout="wide")

st.title("🪐 Exoplanet Habitability Predictor")
st.markdown("**Machine Learning model trained on NASA/PHL data**")

# ====================== DATA LOADING ======================
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('exoplanet_model.pkl')
        scaler = joblib.load('exoplanet_scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        return None, None

@st.cache_data
def load_data():
    df = pd.read_csv("data/raw/phl_exoplanet_catalog.csv")  # update filename if needed
    return df

df = load_data()

model, scaler = load_assets()

if model is None:
    st.error("Error: Trained model artifacts not found. Please run your 'train_esi.py' script first.")
else:
    st.write("Modify the sliders below to simulate a discovered exoplanet and evaluate its physical similarity to Earth.")

# ====================== SIDEBAR ======================
st.sidebar.header("Project Info")
st.sidebar.info("Part of my Data Science Portfolio for Master's placement applications.")

# ====================== TABS ======================
tab1, tab2, tab3 = st.tabs(["🔮 Predict Habitability", "📊 Data Explorer", "📈 Insights"])

with tab1:
    st.header("Make a Prediction")
    
    col1, col2 = st.columns(2)

    with col1:
        radius = st.slider("Planet Radius (Earth Radii)", min_value=0.1, max_value=15.0, value=1.0, step=0.1)
        mass = st.slider("Planet Mass (Earth Masses)", min_value=0.1, max_value=100.0, value=1.0, step=0.1)

    with col2:
        distance = st.slider("Orbital Distance (AU)", min_value=0.01, max_value=10.0, value=1.0, step=0.05)
        s_temp = st.slider("Host Star Temperature (Kelvin)", min_value=2000, max_value=10000, value=5778, step=50)

    # Prediction Action
    if st.button("Evaluate Planet Metrics", type="primary"):
        # Format the user inputs exactly how the model expects them
        input_data = np.array([[radius, mass, distance, s_temp]])
        input_scaled = scaler.transform(input_data)

        raw_prediction = model.predict(input_scaled)[0]
        esi_percentage = min(max(raw_prediction * 100, 0.0), 100.0) # Convert to clean 0-100% scale

        # Visualise output
        st.subheader("Analysis Output")
        st.metric(label="Calculated Earth Similarity Index", value=f"{esi_percentage:.1f}%")

        if esi_percentage >= 80.0:
            st.success("🟢 High Similarity World: This planet shares structural properties closely aligned with Earth. High potential for rocky composition within an active energetic zone.")
        elif esi_percentage >= 50.0:
            st.warning("🟡 Moderate/Sub-Optimal Similarity World: Extreme surface conditions or mass scales likely present. Could represent a Super-Earth or a colder Jovian transition zone.")
        else:
            st.error("🔴 Low Similarity World: Environment radically divergent from Earth baselines (likely an extreme gas giant or a tightly locked scorched world).")

with tab2:
    st.header("Dataset Explorer")
    st.dataframe(df.head(50), width='stretch')
    
    # Simple visualization
    fig = px.scatter(df, x="P_RADIUS", y="P_SEMI_MAJOR_AXIS", 
                     color="P_HABITABLE", 
                     hover_name="P_NAME",
                     title="Planet Radius vs Equilibrium Temperature")
    st.plotly_chart(fig, width='content')

with tab3:
    st.header("Coming Soon")
    st.write("Model training, feature importance, and full results will go here.")

st.caption("Built by Ivy Vennard • Data from PHL Exoplanet Catalog")