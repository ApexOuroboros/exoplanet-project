import streamlit as st

# 1. Base Configuration
st.set_page_config(
    page_title="Data Science Portfolio", 
    page_icon="🚀", 
    layout="wide"
)

# 2. Define Explicit Page Multi-Routing
# Points exactly to your UI-only files inside the 'pages/' directory
homepage = st.Page("homepage.py", title="Portfolio Home", icon="🏠", default=True)
exoplanet_app = st.Page("pages/exoplanet_model.py", title="Exoplanet Predictor", icon="🌌")
#history_app = st.Page("pages/artifact_classifier.py", title="Ancient Artifact Classifier", icon="🏛️")

# 3. Instantiate Navigation Layout
pg = st.navigation(
    {
        "Overview": [homepage],
        "Machine Learning Projects": [exoplanet_app], #artifact_app
    }
)

# 4. Render Sidebar Navigation & Current Page Content
pg.run()


st.title("Welcome to my Data Science Portfolio")
st.markdown("""
This interactive platform hosts production-grade machine learning models built during my Master's studies.
* Use the sidebar navigation menu to seamlessly switch between applications.
* Explore the underlying architectural code by checking out the GitHub repository linked below.
""")