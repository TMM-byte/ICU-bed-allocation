"""
Main training script for ICU Allocation RL Agent
Supports SDG 3: Good Health and Well-being
"""

import os
import sys
import argparse
import json
import pandas as pd
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.dataset_generator import HealthcareDataGenerator
from environments.icu_env import ICUAllocationEnv
from agents.rl_agent import ICUAllocationAgent, BaselineAgent


def main(args):
    """
    Main training function.

    Args:
        args: Command line arguments
    """
    print("\n" + "="*70)
    print("ICU BED ALLOCATION - REINFORCEMENT LEARNING SYSTEM")
    print("Supporting SDG 3: Good Health and Well-being")
    print("="*70 + "\n")

    # Step 1: Generate or load dataset
    print("[1/5] Loading Healthcare Dataset...")

    if not os.path.exists('./data/patient_data.csv'):
        print("  Generating synthetic dataset...")
        generator = HealthcareDataGenerator(seed=args.seed)
        patient_df = generator.generate_patient_data(n_patients=args.n_patients)
        icu_config = generator.generate_icu_configuration()
        generator.save_data(patient_df, icu_config, output_dir='./data')
        generator.get_statistics(patient_df)
    else:
        print("  Loading existing dataset...")
        patient_df = pd.read_csv('./data/patient_data.csv')
        patient_df['arrival_time'] = pd.to_datetime(patient_df['arrival_time'])

        with open('./data/icu_config.json', 'r') as f:
            icu_config = json.load(f)

        print(f"  ✓ Loaded {len(patient_df)} patients")

    # Step 2: Create environment
    print("\n[2/5] Creating ICU Allocation Environment...")
    env = ICUAllocationEnv(
        patient_data=patient_df,
        icu_config=icu_config,
        max_steps=args.max_steps
    )
    print(f"  ✓ Environment created")
    print(f"    Total beds: {icu_config['total_beds']}")
    print(f"    Max steps per episode: {args.max_steps}")

    # Step 3: Initialize agent
    print(f"\n[3/5] Initializing {args.algorithm} Agent...")
    agent = ICUAllocationAgent(
        env=env,
        algorithm=args.algorithm,
        learning_rate=args.learning_rate,
        verbose=1
    )

    # Step 4: Train agent
    if not args.skip_training:
        print(f"\n[4/5] Training Agent...")
        print(f"  Training timesteps: {args.total_timesteps}")
        print(f"  This may take several minutes...")

        agent.train(
            total_timesteps=args.total_timesteps,
            eval_freq=args.eval_freq,
            save_path=args.save_path,
            monitor_fairness=True
        )

        print("\n  ✓ Training complete!")
    else:
        print("\n[4/5] Skipping training (loading existing model)...")
        if os.path.exists(args.save_path + '.zip'):
            agent.load(args.save_path)
        else:
            print(f"  Error: Model not found at {args.save_path}")
            return

    # Step 5: Evaluate agent
    print(f"\n[5/5] Evaluating Agent...")

    # Evaluate RL agent
    print("\n  Evaluating RL Agent:")
    rl_results = agent.evaluate(
        n_episodes=args.eval_episodes,
        render=args.render
    )

    # Evaluate baseline for comparison
    print("\n  Evaluating Baseline Agent (for comparison):")
    baseline_agent = BaselineAgent(env)
    baseline_results = baseline_agent.evaluate(n_episodes=args.eval_episodes)

    # Compare results
    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON")
    print("="*70)
    print(f"\nRL Agent ({args.algorithm}):")
    print(f"  Mean Reward: {rl_results['mean_reward']:.2f} ± {rl_results['std_reward']:.2f}")

    print(f"\nBaseline Agent (Rule-based):")
    print(f"  Mean Reward: {baseline_results['mean_reward']:.2f} ± {baseline_results['std_reward']:.2f}")

    improvement = (
        (rl_results['mean_reward'] - baseline_results['mean_reward']) /
        abs(baseline_results['mean_reward']) * 100
    )
    print(f"\nImprovement: {improvement:+.1f}%")

    # Fairness analysis
    if 'fairness_metrics' in rl_results:
        print("\n" + "="*70)
        print("FAIRNESS ANALYSIS")
        print("="*70)
        print("\nEthical Consideration:")
        print("The following metrics help identify potential biases in the model.")
        print("Review these carefully before deployment.\n")

        fairness = rl_results['fairness_metrics']

        if 'admission_by_ethnicity' in fairness:
            print("Admission Rate by Ethnicity:")
            for ethnicity, stats in fairness['admission_by_ethnicity'].get('mean', {}).items():
                count = fairness['admission_by_ethnicity'].get('count', {}).get(ethnicity, 0)
                print(f"  {ethnicity}: {stats*100:.1f}% (n={count})")

        if 'admission_by_gender' in fairness:
            print("\nAdmission Rate by Gender:")
            for gender, stats in fairness['admission_by_gender'].get('mean', {}).items():
                count = fairness['admission_by_gender'].get('count', {}).get(gender, 0)
                print(f"  {gender}: {stats*100:.1f}% (n={count})")

        if 'wait_time_by_insurance' in fairness:
            print("\nAverage Wait Time by Insurance:")
            for insurance, wait_time in fairness['wait_time_by_insurance'].items():
                print(f"  {insurance}: {wait_time:.1f} hours")

    # Save results
    results_path = './results/'
    os.makedirs(results_path, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f'{results_path}/evaluation_{timestamp}.json'

    with open(results_file, 'w') as f:
        json.dump({
            'rl_agent': rl_results,
            'baseline_agent': baseline_results,
            'improvement_pct': improvement,
            'config': vars(args)
        }, f, indent=2, default=str)

    print(f"\n✓ Results saved to: {results_file}")

    # Final recommendations
    print("\n" + "="*70)
    print("RECOMMENDATIONS FOR DEPLOYMENT")
    print("="*70)
    print("""
1. VALIDATION: Have medical professionals validate the model's decisions
2. BIAS TESTING: Conduct thorough bias testing across all demographics
3. HUMAN OVERSIGHT: Always include human decision-makers in the loop
4. MONITORING: Continuously monitor fairness metrics in production
5. TRANSPARENCY: Document model decisions for accountability
6. COMPLIANCE: Ensure HIPAA and regulatory compliance
7. ETHICS REVIEW: Obtain ethics board approval before deployment
8. EXPLAINABILITY: Implement model interpretability tools

This model is a DECISION SUPPORT TOOL, not a replacement for
human medical judgment.
    """)
    print("="*70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train RL agent for ICU bed allocation'
    )

    # Data arguments
    parser.add_argument(
        '--n-patients',
        type=int,
        default=1000,
        help='Number of patients to generate (default: 1000)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed (default: 42)'
    )

    # Environment arguments
    parser.add_argument(
        '--max-steps',
        type=int,
        default=500,
        help='Maximum steps per episode (default: 500)'
    )

    # Training arguments
    parser.add_argument(
        '--algorithm',
        type=str,
        default='PPO',
        choices=['PPO', 'DQN'],
        help='RL algorithm to use (default: PPO)'
    )
    parser.add_argument(
        '--total-timesteps',
        type=int,
        default=50000,
        help='Total training timesteps (default: 50000)'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=3e-4,
        help='Learning rate (default: 3e-4)'
    )
    parser.add_argument(
        '--eval-freq',
        type=int,
        default=5000,
        help='Evaluation frequency (default: 5000)'
    )

    # Evaluation arguments
    parser.add_argument(
        '--eval-episodes',
        type=int,
        default=10,
        help='Number of evaluation episodes (default: 10)'
    )
    parser.add_argument(
        '--render',
        action='store_true',
        help='Render environment during evaluation'
    )

    # Model arguments
    parser.add_argument(
        '--save-path',
        type=str,
        default='./models/icu_agent',
        help='Path to save/load model (default: ./models/icu_agent)'
    )
    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='Skip training and only evaluate'
    )

    args = parser.parse_args()

    # Run main function
    try:
        main(args)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
