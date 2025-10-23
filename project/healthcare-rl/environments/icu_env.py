"""
Custom OpenAI Gym Environment for ICU Bed Allocation
Simulates real-time ICU bed assignment decisions
"""

import gym
from gym import spaces
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional
import json


class ICUAllocationEnv(gym.Env):
    """
    Custom Gym Environment for ICU Bed Allocation.

    The agent must decide which patients to admit to ICU beds when demand
    exceeds capacity, balancing medical urgency, fairness, and resource efficiency.

    State Space:
        - Current bed occupancy
        - Waiting patients (severity, demographics, wait time)
        - Resource availability (staff, equipment)

    Action Space:
        - Discrete: Which patient to admit (or wait)

    Reward Function:
        - Positive: Admitting high-severity patients promptly
        - Negative: Patient deterioration while waiting, unfair allocation
        - Bonus: Efficient resource utilization
    """

    metadata = {'render.modes': ['human']}

    def __init__(
        self,
        patient_data: pd.DataFrame,
        icu_config: Dict,
        max_steps: int = 1000,
        time_step_hours: float = 1.0
    ):
        """
        Initialize the ICU allocation environment.

        Args:
            patient_data: DataFrame with patient arrival data
            icu_config: ICU configuration dictionary
            max_steps: Maximum number of time steps per episode
            time_step_hours: Hours per simulation step
        """
        super(ICUAllocationEnv, self).__init__()

        self.patient_data = patient_data.copy()
        self.icu_config = icu_config
        self.max_steps = max_steps
        self.time_step_hours = time_step_hours

        # ICU capacity
        self.total_beds = icu_config['total_beds']
        self.critical_beds = icu_config['critical_care_beds']
        self.standard_beds = icu_config['standard_beds']

        # State tracking
        self.current_step = 0
        self.current_time = pd.Timestamp('2024-01-01')
        self.occupied_beds = []  # List of (patient_id, admission_time, discharge_time)
        self.waiting_queue = []  # List of waiting patients
        self.patient_outcomes = []  # Track all outcomes for metrics

        # Action space: Admit patient index from queue (0 to max_queue_size) or wait (-1)
        self.max_queue_size = 20
        self.action_space = spaces.Discrete(self.max_queue_size + 1)

        # Observation space: [bed_occupancy, queue_features, resource_availability]
        # This is a simplified representation
        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(50,),  # Flattened state representation
            dtype=np.float32
        )

        # Metrics tracking
        self.reset_metrics()

    def reset_metrics(self):
        """Reset performance metrics."""
        self.metrics = {
            'patients_admitted': 0,
            'patients_rejected': 0,
            'total_wait_time': 0,
            'patients_deteriorated': 0,
            'avg_severity_admitted': [],
            'fairness_scores': [],
            'bed_utilization': [],
        }

    def reset(self) -> np.ndarray:
        """
        Reset the environment to initial state.

        Returns:
            Initial observation
        """
        self.current_step = 0
        self.current_time = pd.Timestamp('2024-01-01')
        self.occupied_beds = []
        self.waiting_queue = []
        self.patient_outcomes = []
        self.reset_metrics()

        # Shuffle patient data for variety
        self.patient_data = self.patient_data.sample(frac=1).reset_index(drop=True)

        return self._get_observation()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one time step in the environment.

        Args:
            action: Action to take (patient index to admit, or wait)

        Returns:
            observation: Current state
            reward: Reward for the action
            done: Whether episode is complete
            info: Additional information
        """
        reward = 0
        info = {}

        # Advance time
        self.current_time += pd.Timedelta(hours=self.time_step_hours)
        self.current_step += 1

        # 1. Process discharges (patients leaving ICU)
        reward += self._process_discharges()

        # 2. Add new patient arrivals to queue
        self._process_arrivals()

        # 3. Process agent's action (admit patient or wait)
        if action < len(self.waiting_queue) and self._get_available_beds() > 0:
            # Admit selected patient
            reward += self._admit_patient(action)
        elif action >= len(self.waiting_queue) and len(self.waiting_queue) > 0:
            # Invalid action: selected patient doesn't exist
            reward -= 5  # Small penalty for invalid action

        # 4. Update waiting patients (deterioration, fairness penalty)
        reward += self._update_waiting_patients()

        # 5. Calculate bed utilization bonus
        utilization = len(self.occupied_beds) / self.total_beds
        self.metrics['bed_utilization'].append(utilization)
        reward += utilization * 2  # Encourage efficient bed use

        # 6. Check if episode is done
        done = (
            self.current_step >= self.max_steps or
            len(self.patient_data) == 0
        )

        # 7. Compile info
        info = {
            'current_time': str(self.current_time),
            'occupied_beds': len(self.occupied_beds),
            'waiting_patients': len(self.waiting_queue),
            'available_beds': self._get_available_beds(),
            'metrics': self.metrics.copy()
        }

        return self._get_observation(), reward, done, info

    def _get_observation(self) -> np.ndarray:
        """
        Get current state observation.

        Returns:
            Flattened state vector
        """
        obs = []

        # Bed occupancy (normalized)
        obs.append(len(self.occupied_beds) / self.total_beds)

        # Waiting queue stats (top 5 patients)
        queue_features = []
        for i in range(5):
            if i < len(self.waiting_queue):
                patient = self.waiting_queue[i]
                queue_features.extend([
                    patient['severity_score'] / 71,  # Normalized
                    patient['priority'] / 4,
                    patient['wait_time_hours'] / 24,
                    patient['age'] / 100,
                ])
            else:
                queue_features.extend([0, 0, 0, 0])
        obs.extend(queue_features)

        # Resource availability
        obs.append(self._get_available_beds() / self.total_beds)

        # Current severity in ICU (average)
        if self.occupied_beds:
            avg_severity = np.mean([p['severity_score'] for p in self.occupied_beds])
            obs.append(avg_severity / 71)
        else:
            obs.append(0)

        # Time of day (cyclical encoding)
        hour = self.current_time.hour
        obs.extend([
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24)
        ])

        # Pad to fixed size
        while len(obs) < 50:
            obs.append(0)

        return np.array(obs[:50], dtype=np.float32)

    def _process_arrivals(self):
        """Add new patient arrivals to the waiting queue."""
        # Get patients arriving at current time (within time window)
        time_window_end = self.current_time + pd.Timedelta(hours=self.time_step_hours)

        new_arrivals = self.patient_data[
            (self.patient_data['arrival_time'] >= self.current_time) &
            (self.patient_data['arrival_time'] < time_window_end)
        ]

        for _, patient_row in new_arrivals.iterrows():
            patient = {
                'patient_id': patient_row['patient_id'],
                'arrival_time': self.current_time,
                'wait_time_hours': 0,
                'severity_score': patient_row['severity_score'],
                'priority': patient_row['priority'],
                'age': patient_row['age'],
                'gender': patient_row['gender'],
                'ethnicity': patient_row['ethnicity'],
                'predicted_los_days': patient_row['predicted_los_days'],
                'insurance': patient_row['insurance'],
                'deterioration_risk': self._calculate_deterioration_risk(patient_row),
            }
            self.waiting_queue.append(patient)

        # Remove processed patients from data
        self.patient_data = self.patient_data[
            self.patient_data['arrival_time'] >= time_window_end
        ]

    def _process_discharges(self) -> float:
        """
        Process patient discharges and calculate reward.

        Returns:
            Reward from discharges
        """
        reward = 0
        discharged = []

        for i, patient in enumerate(self.occupied_beds):
            if self.current_time >= patient['discharge_time']:
                discharged.append(i)
                # Small reward for successful discharge
                reward += 5

        # Remove discharged patients
        for i in sorted(discharged, reverse=True):
            self.occupied_beds.pop(i)

        return reward

    def _admit_patient(self, queue_index: int) -> float:
        """
        Admit a patient from the waiting queue.

        Args:
            queue_index: Index of patient in waiting queue

        Returns:
            Reward for admission decision
        """
        if queue_index >= len(self.waiting_queue):
            return -5  # Invalid action

        patient = self.waiting_queue.pop(queue_index)

        # Calculate discharge time
        los_hours = patient['predicted_los_days'] * 24
        discharge_time = self.current_time + pd.Timedelta(hours=los_hours)

        # Add to occupied beds
        patient['admission_time'] = self.current_time
        patient['discharge_time'] = discharge_time
        self.occupied_beds.append(patient)

        # Calculate reward based on multiple factors
        reward = 0

        # 1. Severity-based reward (prioritize high-severity patients)
        severity_reward = (patient['severity_score'] / 71) * 20
        reward += severity_reward

        # 2. Wait time penalty reduction (shorter wait is better)
        wait_penalty = -(patient['wait_time_hours'] / 24) * 5
        reward += wait_penalty

        # 3. Timeliness bonus for critical patients
        if patient['priority'] == 1:  # Critical
            if patient['wait_time_hours'] < 2:
                reward += 15  # Bonus for rapid admission
            else:
                reward -= 10  # Penalty for delayed critical care

        # 4. Fairness consideration
        # Track metrics for bias detection
        self.metrics['patients_admitted'] += 1
        self.metrics['avg_severity_admitted'].append(patient['severity_score'])
        self.metrics['total_wait_time'] += patient['wait_time_hours']

        # Record outcome
        self.patient_outcomes.append({
            'patient_id': patient['patient_id'],
            'admitted': True,
            'wait_time_hours': patient['wait_time_hours'],
            'severity': patient['severity_score'],
            'ethnicity': patient['ethnicity'],
            'gender': patient['gender'],
            'insurance': patient['insurance'],
        })

        return reward

    def _update_waiting_patients(self) -> float:
        """
        Update waiting patients and calculate penalties.

        Returns:
            Reward/penalty for waiting queue management
        """
        reward = 0

        for patient in self.waiting_queue:
            # Increment wait time
            patient['wait_time_hours'] += self.time_step_hours

            # Check for deterioration
            deterioration_occurred = self._check_deterioration(patient)

            if deterioration_occurred:
                # Severe penalty for patient deterioration
                reward -= 30
                self.metrics['patients_deteriorated'] += 1

                # Update severity
                patient['severity_score'] = min(71, patient['severity_score'] * 1.1)

            # Excessive wait time penalty (especially for critical patients)
            if patient['priority'] == 1 and patient['wait_time_hours'] > 4:
                reward -= 10
            elif patient['priority'] == 2 and patient['wait_time_hours'] > 12:
                reward -= 5

        return reward

    def _check_deterioration(self, patient: Dict) -> bool:
        """
        Check if a patient deteriorates while waiting.

        Args:
            patient: Patient dictionary

        Returns:
            True if deterioration occurred
        """
        # Risk increases with wait time and severity
        base_risk = patient['deterioration_risk']
        time_factor = patient['wait_time_hours'] / 24
        risk = base_risk * (1 + time_factor)

        return np.random.random() < risk

    def _calculate_deterioration_risk(self, patient_row: pd.Series) -> float:
        """
        Calculate patient's risk of deterioration.

        Args:
            patient_row: Patient data row

        Returns:
            Deterioration risk probability
        """
        # Higher severity = higher risk
        severity_factor = patient_row['severity_score'] / 71

        # Age factor (older patients more vulnerable)
        age_factor = (patient_row['age'] - 18) / (95 - 18)

        # Comorbidities increase risk
        comorbidity_count = (
            patient_row['has_diabetes'] +
            patient_row['has_hypertension'] +
            patient_row['has_heart_disease']
        )
        comorbidity_factor = comorbidity_count / 3

        # Combined risk (0-1 scale)
        risk = (severity_factor * 0.5 + age_factor * 0.2 + comorbidity_factor * 0.3) * 0.1

        return min(0.3, risk)  # Cap at 30% per time step

    def _get_available_beds(self) -> int:
        """Get number of available ICU beds."""
        return self.total_beds - len(self.occupied_beds)

    def render(self, mode='human'):
        """
        Render the environment state.

        Args:
            mode: Rendering mode
        """
        if mode == 'human':
            print(f"\n{'='*60}")
            print(f"Time: {self.current_time}")
            print(f"Step: {self.current_step}/{self.max_steps}")
            print(f"Occupied Beds: {len(self.occupied_beds)}/{self.total_beds}")
            print(f"Waiting Patients: {len(self.waiting_queue)}")

            if self.waiting_queue:
                print(f"\nTop 3 Waiting Patients:")
                for i, patient in enumerate(self.waiting_queue[:3]):
                    print(f"  {i}. ID:{patient['patient_id']} "
                          f"Severity:{patient['severity_score']:.1f} "
                          f"Priority:{patient['priority']} "
                          f"Wait:{patient['wait_time_hours']:.1f}h")

            print(f"{'='*60}\n")

    def get_fairness_metrics(self) -> Dict:
        """
        Calculate fairness metrics across demographics.

        Returns:
            Dictionary of fairness statistics
        """
        if not self.patient_outcomes:
            return {}

        df = pd.DataFrame(self.patient_outcomes)

        metrics = {}

        # Admission rate by ethnicity
        if 'ethnicity' in df.columns:
            ethnicity_stats = df.groupby('ethnicity')['admitted'].agg(['mean', 'count'])
            metrics['admission_by_ethnicity'] = ethnicity_stats.to_dict()

        # Admission rate by gender
        if 'gender' in df.columns:
            gender_stats = df.groupby('gender')['admitted'].agg(['mean', 'count'])
            metrics['admission_by_gender'] = gender_stats.to_dict()

        # Average wait time by insurance
        if 'insurance' in df.columns:
            insurance_stats = df.groupby('insurance')['wait_time_hours'].mean()
            metrics['wait_time_by_insurance'] = insurance_stats.to_dict()

        return metrics
