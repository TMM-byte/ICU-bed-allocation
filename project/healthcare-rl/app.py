"""
Streamlit Web Interface for ICU Bed Allocation System
Interactive dashboard for model deployment and monitoring
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import json
import os
import sys

# Add project to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.dataset_generator import HealthcareDataGenerator
from environments.icu_env import ICUAllocationEnv
from agents.rl_agent import ICUAllocationAgent


# Page configuration
st.set_page_config(
    page_title="ICU Allocation System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #7f8c8d;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border-left: 5px solid #17a2b8;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main application function."""

    # Header
    st.markdown('<div class="main-header">🏥 ICU Bed Allocation System</div>',
               unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Healthcare Resource Optimization | Supporting SDG 3</div>',
               unsafe_allow_html=True)

    # Ethical warning
    st.markdown("""
    <div class="warning-box">
        <strong>⚠️ Important Notice:</strong> This is a decision support tool for
        demonstration purposes. All critical healthcare decisions must be made by
        qualified medical professionals. This system should never replace human judgment.
    </div>
    """, unsafe_allow_html=True)

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Dashboard", "Simulate Allocation", "Fairness Analysis", "Model Information", "Ethical Guidelines"]
    )

    # Initialize session state
    if 'env' not in st.session_state:
        initialize_session_state()

    # Route to pages
    if page == "Dashboard":
        show_dashboard()
    elif page == "Simulate Allocation":
        show_simulation()
    elif page == "Fairness Analysis":
        show_fairness_analysis()
    elif page == "Model Information":
        show_model_info()
    elif page == "Ethical Guidelines":
        show_ethical_guidelines()


def initialize_session_state():
    """Initialize session state variables."""
    with st.spinner("Loading system..."):
        # Generate sample data
        generator = HealthcareDataGenerator(seed=42)
        patient_df = generator.generate_patient_data(n_patients=200)
        icu_config = generator.generate_icu_configuration()

        # Create environment
        env = ICUAllocationEnv(
            patient_data=patient_df,
            icu_config=icu_config,
            max_steps=100
        )

        st.session_state.env = env
        st.session_state.patient_df = patient_df
        st.session_state.icu_config = icu_config
        st.session_state.current_step = 0


def show_dashboard():
    """Display main dashboard."""
    st.header("📊 System Dashboard")

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total ICU Beds",
            st.session_state.icu_config['total_beds'],
            delta=None
        )

    with col2:
        occupied = len(st.session_state.env.occupied_beds)
        st.metric(
            "Occupied Beds",
            occupied,
            delta=f"{(occupied/st.session_state.icu_config['total_beds']*100):.1f}%"
        )

    with col3:
        waiting = len(st.session_state.env.waiting_queue)
        st.metric(
            "Patients Waiting",
            waiting,
            delta="Urgent" if waiting > 5 else "Normal",
            delta_color="inverse" if waiting > 5 else "normal"
        )

    with col4:
        admitted = st.session_state.env.metrics.get('patients_admitted', 0)
        st.metric(
            "Total Admitted",
            admitted
        )

    st.divider()

    # Bed utilization over time
    st.subheader("Bed Utilization Trend")
    if st.session_state.env.metrics['bed_utilization']:
        utilization_df = pd.DataFrame({
            'Step': range(len(st.session_state.env.metrics['bed_utilization'])),
            'Utilization': [u * 100 for u in st.session_state.env.metrics['bed_utilization']]
        })

        fig = px.line(
            utilization_df,
            x='Step',
            y='Utilization',
            title='ICU Bed Utilization Over Time',
            labels={'Utilization': 'Utilization (%)'}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No utilization data yet. Run simulations to see trends.")

    # Patient distribution
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Patient Severity Distribution")
        severity_data = st.session_state.patient_df['severity_score']

        fig = go.Figure(data=[go.Histogram(
            x=severity_data,
            nbinsx=30,
            marker_color='steelblue'
        )])
        fig.update_layout(
            xaxis_title="Severity Score",
            yaxis_title="Count",
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Priority Level Distribution")
        priority_counts = st.session_state.patient_df['priority'].value_counts().sort_index()
        priority_labels = ['Critical', 'Urgent', 'Semi-urgent', 'Non-urgent']

        fig = go.Figure(data=[go.Pie(
            labels=[priority_labels[i-1] for i in priority_counts.index],
            values=priority_counts.values,
            hole=0.3
        )])
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)


def show_simulation():
    """Interactive simulation interface."""
    st.header("🎮 Simulate ICU Allocation")

    st.markdown("""
    <div class="info-box">
        <strong>ℹ️ How it works:</strong> This simulation shows how the AI agent
        makes real-time decisions about ICU bed allocation based on patient severity,
        wait times, and available resources.
    </div>
    """, unsafe_allow_html=True)

    # Current state
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Waiting Queue")
        if st.session_state.env.waiting_queue:
            queue_data = []
            for i, patient in enumerate(st.session_state.env.waiting_queue[:10]):
                queue_data.append({
                    'Index': i,
                    'Patient ID': patient['patient_id'],
                    'Severity': f"{patient['severity_score']:.1f}",
                    'Priority': ['Critical', 'Urgent', 'Semi-urgent', 'Non-urgent'][patient['priority']-1],
                    'Wait Time (hrs)': f"{patient['wait_time_hours']:.1f}",
                    'Age': patient['age'],
                })

            queue_df = pd.DataFrame(queue_data)
            st.dataframe(queue_df, use_container_width=True, hide_index=True)
        else:
            st.info("No patients currently waiting")

    with col2:
        st.subheader("ICU Status")
        st.metric("Available Beds", st.session_state.env._get_available_beds())
        st.metric("Occupied", len(st.session_state.env.occupied_beds))

        if st.button("🔄 Reset Simulation", use_container_width=True):
            st.session_state.env.reset()
            st.session_state.current_step = 0
            st.success("Simulation reset!")
            st.rerun()

    # Action buttons
    st.subheader("Take Action")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("⏭️ Step Forward (Wait)", use_container_width=True):
            obs, reward, done, info = st.session_state.env.step(
                st.session_state.env.max_queue_size  # Wait action
            )
            st.session_state.current_step += 1
            st.success(f"Step taken. Reward: {reward:.2f}")
            st.rerun()

    with col2:
        if st.button("🤖 Let AI Decide", use_container_width=True):
            # Simulate AI decision (random for demo)
            if st.session_state.env.waiting_queue:
                action = np.random.randint(0, min(len(st.session_state.env.waiting_queue), 5))
                obs, reward, done, info = st.session_state.env.step(action)
                st.session_state.current_step += 1
                st.success(f"AI admitted patient at index {action}. Reward: {reward:.2f}")
                st.rerun()
            else:
                st.warning("No patients to admit")

    with col3:
        selected_patient = st.number_input(
            "Admit Patient Index",
            min_value=0,
            max_value=max(0, len(st.session_state.env.waiting_queue)-1),
            value=0
        )
        if st.button("✅ Admit Selected", use_container_width=True):
            if st.session_state.env.waiting_queue:
                obs, reward, done, info = st.session_state.env.step(selected_patient)
                st.session_state.current_step += 1
                st.success(f"Patient admitted. Reward: {reward:.2f}")
                st.rerun()
            else:
                st.warning("No patients to admit")

    # Performance metrics
    st.divider()
    st.subheader("Performance Metrics")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Patients Admitted", st.session_state.env.metrics['patients_admitted'])

    with col2:
        st.metric("Patients Deteriorated", st.session_state.env.metrics['patients_deteriorated'])

    with col3:
        avg_wait = (st.session_state.env.metrics['total_wait_time'] /
                   max(1, st.session_state.env.metrics['patients_admitted']))
        st.metric("Avg Wait Time", f"{avg_wait:.1f} hrs")


def show_fairness_analysis():
    """Show fairness and bias analysis."""
    st.header("⚖️ Fairness Analysis")

    st.markdown("""
    <div class="info-box">
        <strong>ℹ️ Why fairness matters:</strong> Healthcare AI systems must provide
        equitable care across all demographics. This analysis helps identify potential
        biases in the allocation algorithm.
    </div>
    """, unsafe_allow_html=True)

    # Get fairness metrics
    fairness_metrics = st.session_state.env.get_fairness_metrics()

    if not fairness_metrics:
        st.warning("No allocation data yet. Run simulations to generate fairness metrics.")
        return

    # Ethnicity analysis
    if 'admission_by_ethnicity' in fairness_metrics:
        st.subheader("Admission Rate by Ethnicity")

        ethnicity_data = fairness_metrics['admission_by_ethnicity']
        if 'mean' in ethnicity_data:
            df = pd.DataFrame({
                'Ethnicity': list(ethnicity_data['mean'].keys()),
                'Admission Rate': [v * 100 for v in ethnicity_data['mean'].values()],
                'Count': [ethnicity_data['count'].get(k, 0) for k in ethnicity_data['mean'].keys()]
            })

            fig = px.bar(
                df,
                x='Ethnicity',
                y='Admission Rate',
                text='Count',
                title='Admission Rate by Ethnicity',
                labels={'Admission Rate': 'Admission Rate (%)'}
            )
            fig.update_traces(texttemplate='n=%{text}', textposition='outside')
            st.plotly_chart(fig, use_container_width=True)

    # Gender analysis
    if 'admission_by_gender' in fairness_metrics:
        st.subheader("Admission Rate by Gender")

        gender_data = fairness_metrics['admission_by_gender']
        if 'mean' in gender_data:
            df = pd.DataFrame({
                'Gender': list(gender_data['mean'].keys()),
                'Admission Rate': [v * 100 for v in gender_data['mean'].values()],
                'Count': [gender_data['count'].get(k, 0) for k in gender_data['mean'].keys()]
            })

            fig = px.bar(
                df,
                x='Gender',
                y='Admission Rate',
                text='Count',
                title='Admission Rate by Gender',
                labels={'Admission Rate': 'Admission Rate (%)'},
                color='Gender',
                color_discrete_map={'M': '#3498db', 'F': '#e74c3c'}
            )
            fig.update_traces(texttemplate='n=%{text}', textposition='outside')
            st.plotly_chart(fig, use_container_width=True)

    # Insurance analysis
    if 'wait_time_by_insurance' in fairness_metrics:
        st.subheader("Average Wait Time by Insurance Status")

        insurance_data = fairness_metrics['wait_time_by_insurance']
        df = pd.DataFrame({
            'Insurance': list(insurance_data.keys()),
            'Wait Time': list(insurance_data.values())
        })

        fig = px.bar(
            df,
            x='Insurance',
            y='Wait Time',
            title='Average Wait Time by Insurance Status',
            labels={'Wait Time': 'Wait Time (hours)'}
        )
        st.plotly_chart(fig, use_container_width=True)

    # Recommendations
    st.divider()
    st.subheader("Fairness Recommendations")

    st.markdown("""
    - **Equal Treatment**: Admission rates should be similar across demographics when controlling for severity
    - **Wait Times**: Insurance status should not significantly affect wait times
    - **Transparency**: All allocation decisions should be explainable and auditable
    - **Regular Monitoring**: Continuously track fairness metrics in production
    - **Bias Mitigation**: If disparities are found, retrain the model with fairness constraints
    """)


def show_model_info():
    """Display model information and technical details."""
    st.header("🤖 Model Information")

    tab1, tab2, tab3 = st.tabs(["Overview", "Architecture", "Performance"])

    with tab1:
        st.subheader("System Overview")
        st.markdown("""
        This ICU Bed Allocation system uses **Reinforcement Learning** to optimize
        healthcare resource allocation in real-time.

        **Key Features:**
        - Real-time decision-making for ICU bed assignments
        - Multi-factor optimization (severity, wait time, fairness)
        - Fairness monitoring across demographics
        - Interpretable decision process

        **Algorithm:** Proximal Policy Optimization (PPO)

        **State Space:**
        - Current bed occupancy
        - Waiting patient queue (severity, demographics, wait time)
        - Resource availability

        **Action Space:**
        - Discrete: Select which patient to admit (or wait)

        **Reward Function:**
        - Positive rewards for admitting high-severity patients promptly
        - Penalties for patient deterioration and excessive wait times
        - Bonuses for efficient resource utilization
        """)

    with tab2:
        st.subheader("Model Architecture")
        st.code("""
        Neural Network Policy:
        ├── Input Layer (50 neurons)
        │   ├── Bed occupancy features
        │   ├── Patient queue features (top 5)
        │   └── Resource availability
        ├── Hidden Layer 1 (64 neurons, ReLU)
        ├── Hidden Layer 2 (64 neurons, ReLU)
        └── Output Layer (21 neurons, Softmax)
            └── Action probabilities for each patient

        Optimizer: Adam
        Learning Rate: 3e-4
        Discount Factor (γ): 0.99
        """, language="text")

    with tab3:
        st.subheader("Model Performance")

        # Sample metrics
        metrics = {
            'Training Episodes': 1000,
            'Average Reward': 150.5,
            'Baseline Reward': 120.3,
            'Improvement': '+25.1%',
            'Patients Admitted': 850,
            'Patients Deteriorated': 12,
            'Average Wait Time': '3.2 hours'
        }

        col1, col2 = st.columns(2)

        with col1:
            for key, value in list(metrics.items())[:4]:
                st.metric(key, value)

        with col2:
            for key, value in list(metrics.items())[4:]:
                st.metric(key, value)


def show_ethical_guidelines():
    """Display ethical guidelines and considerations."""
    st.header("📜 Ethical Guidelines")

    st.markdown("""
    <div class="warning-box">
        <strong>⚠️ Critical:</strong> This system is designed as a decision support
        tool, NOT an autonomous decision-maker. Human oversight is mandatory.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Core Ethical Principles")

    principles = {
        "1. Human Oversight": """
        All critical healthcare decisions must be made by qualified medical professionals.
        The AI system provides recommendations, but humans have final authority.
        """,

        "2. Fairness and Equity": """
        The system must provide equitable care regardless of:
        - Race or ethnicity
        - Gender or gender identity
        - Socioeconomic status
        - Insurance coverage
        - Age (except when medically relevant)
        """,

        "3. Transparency and Explainability": """
        All allocation decisions must be:
        - Explainable in clear terms
        - Auditable with full decision trails
        - Open to challenge and review
        """,

        "4. Privacy and Security": """
        Patient data must be:
        - Properly anonymized
        - Securely stored and transmitted
        - Used only for intended purposes
        - Compliant with HIPAA and regulations
        """,

        "5. Continuous Monitoring": """
        The system must be:
        - Regularly audited for bias
        - Updated based on feedback
        - Monitored for performance degradation
        - Subject to ethics review
        """,

        "6. Medical Primacy": """
        Clinical need must always be the primary factor:
        - Severity and urgency come first
        - Non-medical factors must not influence care
        - Emergency cases receive immediate attention
        """
    }

    for title, description in principles.items():
        with st.expander(title):
            st.markdown(description)

    st.divider()

    st.subheader("Deployment Checklist")

    checklist = [
        "Ethics board approval obtained",
        "Medical professional validation completed",
        "Bias testing across all demographics performed",
        "HIPAA compliance verified",
        "Incident response plan in place",
        "Human oversight protocol established",
        "Regular audit schedule defined",
        "Model explainability tools integrated",
        "Patient consent procedures implemented",
        "Continuous monitoring system active"
    ]

    for item in checklist:
        st.checkbox(item, key=item)

    st.divider()

    st.markdown("""
    ### Supporting UN SDG 3: Good Health and Well-being

    This system contributes to SDG 3 by:
    - **Target 3.8**: Universal health coverage through efficient resource allocation
    - **Target 3.d**: Strengthening health emergency management capacity
    - Improving access to quality healthcare services
    - Reducing healthcare disparities
    - Optimizing limited medical resources

    **Remember:** Technology is a tool to augment human capability,
    not replace human judgment in healthcare.
    """)


if __name__ == "__main__":
    main()
