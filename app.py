import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, time

# Set page config
st.set_page_config(
    page_title="Cab Fare Predictor",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #FF4B4B;
    }
    .metric-box {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #ddd;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

class CabFareApp:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_columns = None
        
    def load_model(self):
        """Load the trained model"""
        try:
            with open('cab_fare_model.pkl', 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            return True
        except FileNotFoundError:
            st.error("Model file not found. Please train the model first.")
            return False
    
    def predict_fare(self, input_features):
        """Predict fare based on input features"""
        # Create feature dataframe
        features_df = pd.DataFrame([input_features])
        
        # Feature engineering (same as training)
        features_df['distance_squared'] = features_df['distance'] ** 2
        features_df['duration_squared'] = features_df['duration'] ** 2
        features_df['hour_sin'] = np.sin(2 * np.pi * features_df['pickup_hour']/24)
        features_df['hour_cos'] = np.cos(2 * np.pi * features_df['pickup_hour']/24)
        
        # Select and scale features
        X = features_df[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        
        # Make prediction
        prediction = self.model.predict(X_scaled)[0]
        return max(2.5, prediction)  # Ensure minimum fare
    
    def create_input_features(self):
        """Create input form for user features"""
        st.sidebar.header("🚕 Trip Details")
        
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            distance = st.slider("Distance (miles)", 0.5, 30.0, 5.0, 0.1)
            passengers = st.slider("Number of Passengers", 1, 6, 1)
        
        with col2:
            duration = st.slider("Duration (minutes)", 3.0, 120.0, 15.0, 1.0)
            day_of_week = st.selectbox("Day of Week", 
                                     ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        
        # Time input
        pickup_time = st.sidebar.time_input("Pickup Time", value=datetime.now().time())
        hour = pickup_time.hour + pickup_time.minute/60
        
        # Map day of week to number
        day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, 
                  "Friday": 4, "Saturday": 5, "Sunday": 6}
        day_num = day_map[day_of_week]
        is_weekend = 1 if day_num >= 5 else 0
        
        return {
            'distance': distance,
            'duration': duration,
            'passengers': passengers,
            'pickup_hour': hour,
            'day_of_week': day_num,
            'is_weekend': is_weekend
        }
    
    def run(self):
        """Run the Streamlit app"""
        st.markdown('<h1 class="main-header">🚕 Cab Fare Predictor</h1>', unsafe_allow_html=True)
        
        # Load model
        if not self.load_model():
            return
        
        # Create input form
        input_features = self.create_input_features()
        
        # Predict button
        if st.sidebar.button("Predict Fare", type="primary"):
            # Make prediction
            predicted_fare = self.predict_fare(input_features)
            
            # Display prediction
            st.markdown("### 📊 Prediction Result")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Estimated Fare", f"${predicted_fare:.2f}")
            
            with col2:
                st.metric("Distance", f"{input_features['distance']} miles")
            
            with col3:
                st.metric("Duration", f"{input_features['duration']} min")
            
            # Additional insights
            st.markdown("### 💡 Insights")
            col1, col2 = st.columns(2)
            
            with col1:
                # Surge pricing insight
                hour = input_features['pickup_hour']
                if (7 <= hour <= 9) or (17 <= hour <= 19):
                    st.info("🚦 Rush hour pricing may apply")
                elif input_features['is_weekend'] and (22 <= hour <= 23 or 0 <= hour <= 2):
                    st.warning("🌙 Weekend night surge pricing may apply")
                else:
                    st.success("✅ Standard pricing")
            
            with col2:
                # Passenger insight
                if input_features['passengers'] > 4:
                    st.info("👥 Large group - may require larger vehicle")
        
        # Demo section
        st.markdown("---")
        st.markdown("### 🎯 Try Different Scenarios")
        
        # Example scenarios
        scenarios = [
            {"label": "Short trip (2 miles, 10 min)", "distance": 2.0, "duration": 10.0},
            {"label": "Medium trip (5 miles, 20 min)", "distance": 5.0, "duration": 20.0},
            {"label": "Long trip (15 miles, 45 min)", "distance": 15.0, "duration": 45.0},
        ]
        
        for scenario in scenarios:
            if st.button(scenario["label"]):
                demo_features = input_features.copy()
                demo_features['distance'] = scenario['distance']
                demo_features['duration'] = scenario['duration']
                demo_fare = self.predict_fare(demo_features)
                st.info(f"Estimated fare for {scenario['label']}: ${demo_fare:.2f}")
        
        # About section
        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.write("""
        This cab fare prediction app uses machine learning to estimate taxi fares based on:
        - Trip distance and duration
        - Number of passengers
        - Time of day and day of week
        - Historical pricing patterns
        
        The model was trained on synthetic data simulating real-world cab fare patterns.
        """)

def main():
    app = CabFareApp()
    app.run()

if __name__ == "__main__":
    main()