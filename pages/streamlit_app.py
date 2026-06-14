import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Exoplanet Habitability Predictor", page_icon="🪐", layout="wide")

st.title("🪐 Exoplanet Habitability Predictor")
st.markdown("**Machine Learning model trained on NASA/PHL data**")

# ====================== DATA LOADING ======================
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/raw/phl_exoplanet_catalog.csv")
        st.success(f"✅ Loaded {len(df):,} planets")
        return df
    except FileNotFoundError:
        st.error("Data file not found. Please place phl_exoplanet_catalog.csv in data/raw/")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

df = load_data()

if df.empty:
    st.stop()

# ====================== SIDEBAR ======================
st.sidebar.header("Project Info")
st.sidebar.info("Part of my Data Science Portfolio for Master's placement applications.")

# ====================== TABS ======================
tab1, tab2, tab3 = st.tabs(["🔮 Predict Habitability", "📊 Data Explorer", "📈 Insights"])

with tab1:
    st.header("Make a Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        radius = st.slider("Planet Radius (Earth radii)", 0.1, 10.0, 1.5, 0.1)
        mass = st.slider("Planet Mass (Earth masses)", 0.1, 20.0, 1.0, 0.1)
        temp = st.slider("Equilibrium Temperature (K)", 100, 500, 280)
    
    with col2:
        star_temp = st.slider("Host Star Temperature (K)", 2000, 10000, 5800)
        distance = st.slider("Distance (parsecs)", 1, 5000, 100)
    
    if st.button("🚀 Predict", type="primary", width='content'):
        # Simple rule-based for now (we'll replace with real model soon)
        if 200 < temp < 400 and radius < 2.5:
            st.success("🌍 **Potentially Habitable!**")
            st.balloons()
        else:
            st.error("❌ Unlikely to be habitable under current model")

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