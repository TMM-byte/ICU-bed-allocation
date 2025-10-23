"""
Healthcare Dataset Generator for ICU Bed Allocation
Generates synthetic patient data inspired by MIMIC-III structure
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Dict
import json


class HealthcareDataGenerator:
    """
    Generates synthetic healthcare data for ICU bed allocation scenarios.

    This simulates patient arrivals with various severity levels, demographics,
    and clinical indicators similar to real healthcare data.

    Ethical Note: Real patient data should be anonymized and used with proper
    IRB approval. This synthetic data is for demonstration purposes only.
    """

    def __init__(self, seed: int = 42):
        """
        Initialize the data generator with a random seed for reproducibility.

        Args:
            seed: Random seed for reproducibility
        """
        np.random.seed(seed)
        self.seed = seed

    def generate_patient_data(self, n_patients: int = 1000) -> pd.DataFrame:
        """
        Generate synthetic patient arrival data with clinical indicators.

        Args:
            n_patients: Number of patients to generate

        Returns:
            DataFrame with patient information
        """

        # Patient demographics
        ages = np.random.normal(65, 15, n_patients).clip(18, 95)

        # Gender distribution (slightly more males in ICU historically)
        # Ethical consideration: Ensure model doesn't discriminate based on gender
        genders = np.random.choice(['M', 'F'], n_patients, p=[0.55, 0.45])

        # Ethnicity distribution (representative sample)
        # Ethical consideration: Model must provide equal care regardless of ethnicity
        ethnicities = np.random.choice(
            ['Caucasian', 'African American', 'Hispanic', 'Asian', 'Other'],
            n_patients,
            p=[0.60, 0.15, 0.15, 0.07, 0.03]
        )

        # Clinical severity scores (APACHE II inspired, 0-71 scale)
        # Higher scores indicate more severe conditions
        severity_scores = np.random.gamma(shape=2, scale=8, size=n_patients).clip(0, 71)

        # Vital signs
        heart_rates = np.random.normal(85, 20, n_patients).clip(40, 160)
        blood_pressures_systolic = np.random.normal(120, 25, n_patients).clip(70, 200)
        respiratory_rates = np.random.normal(18, 6, n_patients).clip(8, 40)
        temperature = np.random.normal(37.0, 1.0, n_patients).clip(35.0, 41.0)

        # Oxygen saturation
        spo2 = np.random.normal(95, 5, n_patients).clip(70, 100)

        # Medical conditions (comorbidities)
        has_diabetes = np.random.choice([0, 1], n_patients, p=[0.7, 0.3])
        has_hypertension = np.random.choice([0, 1], n_patients, p=[0.6, 0.4])
        has_heart_disease = np.random.choice([0, 1], n_patients, p=[0.7, 0.3])

        # Insurance status (shouldn't affect care but tracked for analysis)
        # Ethical consideration: Model must not discriminate based on insurance
        insurance = np.random.choice(
            ['Private', 'Medicare', 'Medicaid', 'Uninsured'],
            n_patients,
            p=[0.50, 0.30, 0.15, 0.05]
        )

        # Predicted length of stay (days)
        los_predicted = np.random.lognormal(1.5, 0.8, n_patients).clip(1, 30)

        # Arrival timestamps (simulating 30 days of admissions)
        start_date = datetime(2024, 1, 1)
        arrival_times = [
            start_date + timedelta(hours=np.random.uniform(0, 30*24))
            for _ in range(n_patients)
        ]

        # Priority level (1=Critical, 2=Urgent, 3=Semi-urgent, 4=Non-urgent)
        # Based on severity score
        priority = np.where(severity_scores > 50, 1,
                   np.where(severity_scores > 35, 2,
                   np.where(severity_scores > 20, 3, 4)))

        # Create DataFrame
        df = pd.DataFrame({
            'patient_id': [f'P{i:04d}' for i in range(n_patients)],
            'arrival_time': arrival_times,
            'age': ages.astype(int),
            'gender': genders,
            'ethnicity': ethnicities,
            'severity_score': severity_scores.round(1),
            'heart_rate': heart_rates.round(0).astype(int),
            'bp_systolic': blood_pressures_systolic.round(0).astype(int),
            'respiratory_rate': respiratory_rates.round(0).astype(int),
            'temperature': temperature.round(1),
            'spo2': spo2.round(0).astype(int),
            'has_diabetes': has_diabetes,
            'has_hypertension': has_hypertension,
            'has_heart_disease': has_heart_disease,
            'insurance': insurance,
            'predicted_los_days': los_predicted.round(1),
            'priority': priority,
        })

        # Sort by arrival time
        df = df.sort_values('arrival_time').reset_index(drop=True)

        return df

    def generate_icu_configuration(self) -> Dict:
        """
        Generate ICU configuration parameters.

        Returns:
            Dictionary with ICU configuration
        """
        config = {
            'total_beds': 20,
            'critical_care_beds': 8,  # For most severe patients
            'standard_beds': 12,       # For less severe patients
            'daily_admission_capacity': 10,
            'avg_patient_los_days': 4.5,
            'staff_capacity': {
                'nurses': 30,
                'doctors': 10,
                'nurse_to_patient_ratio_critical': 1/2,  # 1 nurse per 2 critical patients
                'nurse_to_patient_ratio_standard': 1/4,   # 1 nurse per 4 standard patients
            }
        }
        return config

    def save_data(self, df: pd.DataFrame, config: Dict, output_dir: str = './data'):
        """
        Save generated data to files.

        Args:
            df: Patient DataFrame
            config: ICU configuration
            output_dir: Directory to save files
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        # Save patient data
        df.to_csv(f'{output_dir}/patient_data.csv', index=False)

        # Save configuration
        with open(f'{output_dir}/icu_config.json', 'w') as f:
            json.dump(config, f, indent=2)

        print(f"✓ Saved patient data: {len(df)} patients")
        print(f"✓ Saved ICU configuration: {config['total_beds']} beds")

    def get_statistics(self, df: pd.DataFrame) -> None:
        """
        Print dataset statistics for verification.

        Args:
            df: Patient DataFrame
        """
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        print(f"\nTotal patients: {len(df)}")
        print(f"\nAge distribution:")
        print(f"  Mean: {df['age'].mean():.1f} years")
        print(f"  Range: {df['age'].min()}-{df['age'].max()} years")

        print(f"\nGender distribution:")
        print(df['gender'].value_counts())

        print(f"\nEthnicity distribution:")
        print(df['ethnicity'].value_counts())

        print(f"\nSeverity score distribution:")
        print(f"  Mean: {df['severity_score'].mean():.1f}")
        print(f"  Std: {df['severity_score'].std():.1f}")

        print(f"\nPriority distribution:")
        for priority in sorted(df['priority'].unique()):
            count = (df['priority'] == priority).sum()
            pct = count / len(df) * 100
            priority_name = ['Critical', 'Urgent', 'Semi-urgent', 'Non-urgent'][priority-1]
            print(f"  Priority {priority} ({priority_name}): {count} ({pct:.1f}%)")

        print(f"\nPredicted Length of Stay:")
        print(f"  Mean: {df['predicted_los_days'].mean():.1f} days")
        print(f"  Median: {df['predicted_los_days'].median():.1f} days")

        print("\n" + "="*60)


if __name__ == "__main__":
    # Generate synthetic dataset
    generator = HealthcareDataGenerator(seed=42)

    # Generate patient data
    print("Generating synthetic healthcare data...")
    patient_df = generator.generate_patient_data(n_patients=1000)

    # Generate ICU configuration
    icu_config = generator.generate_icu_configuration()

    # Display statistics
    generator.get_statistics(patient_df)

    # Save data
    generator.save_data(patient_df, icu_config)

    print("\n✓ Dataset generation complete!")
    print("\nEthical Note:")
    print("This synthetic data is for demonstration only.")
    print("Real healthcare AI systems must:")
    print("  1. Use properly anonymized data with IRB approval")
    print("  2. Undergo rigorous bias testing across all demographics")
    print("  3. Be validated by medical professionals")
    print("  4. Include human oversight in all critical decisions")
    print("  5. Comply with HIPAA and relevant regulations")
