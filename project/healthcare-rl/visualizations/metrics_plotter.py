"""
Visualization utilities for ICU allocation metrics
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List
import os


class MetricsPlotter:
    """
    Visualize training and evaluation metrics for RL agent.
    """

    def __init__(self, output_dir: str = './visualizations/plots'):
        """
        Initialize the plotter.

        Args:
            output_dir: Directory to save plots
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)

    def plot_training_rewards(
        self,
        rewards: List[float],
        window_size: int = 100,
        save_name: str = 'training_rewards.png'
    ):
        """
        Plot training rewards over time with moving average.

        Args:
            rewards: List of episode rewards
            window_size: Window size for moving average
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        # Plot raw rewards
        ax.plot(rewards, alpha=0.3, label='Episode Reward', color='blue')

        # Plot moving average
        if len(rewards) >= window_size:
            moving_avg = pd.Series(rewards).rolling(window=window_size).mean()
            ax.plot(moving_avg, label=f'Moving Average ({window_size} episodes)',
                   color='red', linewidth=2)

        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Reward', fontsize=12)
        ax.set_title('Training Performance Over Time', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  ✓ Saved plot: {save_path}")

    def plot_fairness_metrics(
        self,
        fairness_data: Dict,
        save_name: str = 'fairness_analysis.png'
    ):
        """
        Plot fairness metrics across demographics.

        Args:
            fairness_data: Dictionary of fairness metrics
            save_name: Filename to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Fairness Analysis Across Demographics',
                    fontsize=16, fontweight='bold')

        # Plot 1: Admission rate by ethnicity
        if 'admission_by_ethnicity' in fairness_data:
            ax = axes[0, 0]
            ethnicity_data = fairness_data['admission_by_ethnicity']

            if 'mean' in ethnicity_data:
                ethnicities = list(ethnicity_data['mean'].keys())
                rates = [ethnicity_data['mean'][e] * 100 for e in ethnicities]
                counts = [ethnicity_data['count'].get(e, 0) for e in ethnicities]

                bars = ax.bar(range(len(ethnicities)), rates, color='steelblue', alpha=0.7)

                # Add count labels
                for i, (bar, count) in enumerate(zip(bars, counts)):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'n={count}', ha='center', va='bottom', fontsize=8)

                ax.set_xticks(range(len(ethnicities)))
                ax.set_xticklabels(ethnicities, rotation=45, ha='right')
                ax.set_ylabel('Admission Rate (%)', fontsize=10)
                ax.set_title('Admission Rate by Ethnicity', fontsize=12, fontweight='bold')
                ax.axhline(y=np.mean(rates), color='red', linestyle='--',
                          label='Average', alpha=0.7)
                ax.legend()
                ax.grid(True, alpha=0.3)

        # Plot 2: Admission rate by gender
        if 'admission_by_gender' in fairness_data:
            ax = axes[0, 1]
            gender_data = fairness_data['admission_by_gender']

            if 'mean' in gender_data:
                genders = list(gender_data['mean'].keys())
                rates = [gender_data['mean'][g] * 100 for g in genders]
                counts = [gender_data['count'].get(g, 0) for g in genders]

                bars = ax.bar(range(len(genders)), rates, color='coral', alpha=0.7)

                for i, (bar, count) in enumerate(zip(bars, counts)):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'n={count}', ha='center', va='bottom', fontsize=10)

                ax.set_xticks(range(len(genders)))
                ax.set_xticklabels(genders)
                ax.set_ylabel('Admission Rate (%)', fontsize=10)
                ax.set_title('Admission Rate by Gender', fontsize=12, fontweight='bold')
                ax.axhline(y=np.mean(rates), color='red', linestyle='--',
                          label='Average', alpha=0.7)
                ax.legend()
                ax.grid(True, alpha=0.3)

        # Plot 3: Wait time by insurance
        if 'wait_time_by_insurance' in fairness_data:
            ax = axes[1, 0]
            insurance_data = fairness_data['wait_time_by_insurance']

            insurances = list(insurance_data.keys())
            wait_times = [insurance_data[ins] for ins in insurances]

            bars = ax.bar(range(len(insurances)), wait_times, color='seagreen', alpha=0.7)

            ax.set_xticks(range(len(insurances)))
            ax.set_xticklabels(insurances, rotation=45, ha='right')
            ax.set_ylabel('Average Wait Time (hours)', fontsize=10)
            ax.set_title('Wait Time by Insurance Status', fontsize=12, fontweight='bold')
            ax.axhline(y=np.mean(wait_times), color='red', linestyle='--',
                      label='Average', alpha=0.7)
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Plot 4: Fairness summary
        ax = axes[1, 1]
        ax.text(0.1, 0.9, 'Fairness Metrics Summary', fontsize=14,
               fontweight='bold', transform=ax.transAxes)

        summary_text = """
Ethical Considerations:

1. EQUAL TREATMENT: The model should
   provide equitable care regardless of
   demographics.

2. BIAS DETECTION: Significant disparities
   across groups may indicate bias.

3. MEDICAL NECESSITY: Admission decisions
   should be based solely on clinical need.

4. TRANSPARENCY: All decisions must be
   explainable and auditable.

5. HUMAN OVERSIGHT: Healthcare
   professionals must validate decisions.
        """

        ax.text(0.1, 0.75, summary_text, fontsize=9,
               transform=ax.transAxes, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        ax.axis('off')

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  ✓ Saved plot: {save_path}")

    def plot_performance_comparison(
        self,
        rl_metrics: Dict,
        baseline_metrics: Dict,
        save_name: str = 'performance_comparison.png'
    ):
        """
        Compare RL agent vs baseline performance.

        Args:
            rl_metrics: RL agent metrics
            baseline_metrics: Baseline agent metrics
            save_name: Filename to save plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('RL Agent vs Baseline Comparison',
                    fontsize=16, fontweight='bold')

        # Plot 1: Reward comparison
        ax = axes[0]
        agents = ['RL Agent', 'Baseline']
        rewards = [
            rl_metrics['mean_reward'],
            baseline_metrics['mean_reward']
        ]
        errors = [
            rl_metrics.get('std_reward', 0),
            baseline_metrics.get('std_reward', 0)
        ]

        bars = ax.bar(agents, rewards, yerr=errors, capsize=5,
                     color=['steelblue', 'coral'], alpha=0.7)

        ax.set_ylabel('Mean Reward', fontsize=12)
        ax.set_title('Average Reward Comparison', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}', ha='center', va='bottom', fontsize=10)

        # Plot 2: Improvement
        ax = axes[1]
        improvement = (
            (rl_metrics['mean_reward'] - baseline_metrics['mean_reward']) /
            abs(baseline_metrics['mean_reward']) * 100
        )

        color = 'green' if improvement > 0 else 'red'
        ax.bar(['Improvement'], [improvement], color=color, alpha=0.7)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_ylabel('Improvement (%)', fontsize=12)
        ax.set_title('Performance Improvement', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add value label
        ax.text(0, improvement, f'{improvement:+.1f}%',
               ha='center', va='bottom' if improvement > 0 else 'top',
               fontsize=14, fontweight='bold')

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  ✓ Saved plot: {save_path}")

    def plot_patient_outcomes(
        self,
        outcomes_df: pd.DataFrame,
        save_name: str = 'patient_outcomes.png'
    ):
        """
        Visualize patient outcomes distribution.

        Args:
            outcomes_df: DataFrame with patient outcomes
            save_name: Filename to save plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Patient Outcomes Analysis',
                    fontsize=16, fontweight='bold')

        # Plot 1: Wait time distribution
        ax = axes[0, 0]
        if 'wait_time_hours' in outcomes_df.columns:
            ax.hist(outcomes_df['wait_time_hours'], bins=30,
                   color='steelblue', alpha=0.7, edgecolor='black')
            ax.set_xlabel('Wait Time (hours)', fontsize=10)
            ax.set_ylabel('Number of Patients', fontsize=10)
            ax.set_title('Wait Time Distribution', fontsize=12, fontweight='bold')
            ax.axvline(outcomes_df['wait_time_hours'].mean(), color='red',
                      linestyle='--', label='Mean', linewidth=2)
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Plot 2: Severity distribution
        ax = axes[0, 1]
        if 'severity' in outcomes_df.columns:
            ax.hist(outcomes_df['severity'], bins=30,
                   color='coral', alpha=0.7, edgecolor='black')
            ax.set_xlabel('Severity Score', fontsize=10)
            ax.set_ylabel('Number of Patients', fontsize=10)
            ax.set_title('Patient Severity Distribution', fontsize=12, fontweight='bold')
            ax.axvline(outcomes_df['severity'].mean(), color='red',
                      linestyle='--', label='Mean', linewidth=2)
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Plot 3: Admission rate
        ax = axes[1, 0]
        if 'admitted' in outcomes_df.columns:
            admission_counts = outcomes_df['admitted'].value_counts()
            labels = ['Admitted' if x else 'Not Admitted' for x in admission_counts.index]
            ax.pie(admission_counts.values, labels=labels, autopct='%1.1f%%',
                  colors=['#2ecc71', '#e74c3c'], startangle=90)
            ax.set_title('Overall Admission Rate', fontsize=12, fontweight='bold')

        # Plot 4: Wait time vs severity
        ax = axes[1, 1]
        if 'wait_time_hours' in outcomes_df.columns and 'severity' in outcomes_df.columns:
            scatter = ax.scatter(outcomes_df['severity'],
                               outcomes_df['wait_time_hours'],
                               c=outcomes_df['admitted'],
                               cmap='RdYlGn', alpha=0.6, s=30)
            ax.set_xlabel('Severity Score', fontsize=10)
            ax.set_ylabel('Wait Time (hours)', fontsize=10)
            ax.set_title('Wait Time vs Severity', fontsize=12, fontweight='bold')
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Admitted', rotation=270, labelpad=15)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  ✓ Saved plot: {save_path}")


if __name__ == "__main__":
    # Example usage
    plotter = MetricsPlotter()

    # Generate sample data for demonstration
    np.random.seed(42)

    # Training rewards
    rewards = np.cumsum(np.random.randn(1000)) + 50
    plotter.plot_training_rewards(rewards)

    # Fairness metrics
    fairness_data = {
        'admission_by_ethnicity': {
            'mean': {'Caucasian': 0.65, 'African American': 0.62,
                    'Hispanic': 0.64, 'Asian': 0.63},
            'count': {'Caucasian': 600, 'African American': 150,
                     'Hispanic': 150, 'Asian': 70}
        },
        'admission_by_gender': {
            'mean': {'M': 0.64, 'F': 0.63},
            'count': {'M': 550, 'F': 450}
        },
        'wait_time_by_insurance': {
            'Private': 3.2, 'Medicare': 3.5,
            'Medicaid': 3.8, 'Uninsured': 4.1
        }
    }
    plotter.plot_fairness_metrics(fairness_data)

    # Performance comparison
    rl_metrics = {'mean_reward': 150, 'std_reward': 20}
    baseline_metrics = {'mean_reward': 120, 'std_reward': 15}
    plotter.plot_performance_comparison(rl_metrics, baseline_metrics)

    print("\n✓ All visualizations generated successfully!")
