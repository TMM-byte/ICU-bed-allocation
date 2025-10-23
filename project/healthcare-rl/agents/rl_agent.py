"""
Reinforcement Learning Agent for ICU Bed Allocation
Implements PPO (Proximal Policy Optimization) using Stable-Baselines3
"""

import os
from typing import Dict, Optional
import numpy as np
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
import pandas as pd


class FairnessMonitorCallback(BaseCallback):
    """
    Custom callback to monitor fairness metrics during training.

    This callback tracks demographic disparities in admission rates and
    wait times to ensure the model doesn't develop biased policies.

    Ethical Consideration: Regular monitoring of fairness metrics is crucial
    to prevent algorithmic bias in healthcare decisions.
    """

    def __init__(self, check_freq: int = 1000, verbose: int = 0):
        """
        Initialize the fairness monitor.

        Args:
            check_freq: Frequency (in steps) to check fairness metrics
            verbose: Verbosity level
        """
        super(FairnessMonitorCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.fairness_history = []

    def _on_step(self) -> bool:
        """
        Called after each environment step.

        Returns:
            True to continue training
        """
        if self.n_calls % self.check_freq == 0:
            # Get fairness metrics from environment
            env = self.training_env.envs[0]

            if hasattr(env, 'get_fairness_metrics'):
                fairness_metrics = env.get_fairness_metrics()

                if fairness_metrics:
                    self.fairness_history.append({
                        'step': self.n_calls,
                        'metrics': fairness_metrics
                    })

                    if self.verbose > 0:
                        print(f"\n[Step {self.n_calls}] Fairness Check:")
                        print(f"  Metrics: {fairness_metrics}")

        return True

    def _on_training_end(self) -> None:
        """Called at the end of training."""
        if self.fairness_history and self.verbose > 0:
            print("\n" + "="*60)
            print("FAIRNESS MONITORING SUMMARY")
            print("="*60)
            print(f"Total fairness checks: {len(self.fairness_history)}")
            print("\nRecommendation: Review fairness metrics for any demographic")
            print("disparities before deploying the model.")
            print("="*60)


class ICUAllocationAgent:
    """
    Reinforcement Learning agent for ICU bed allocation.

    Uses PPO (Proximal Policy Optimization) algorithm which is well-suited
    for continuous control problems with complex state spaces.

    Alternative: DQN (Deep Q-Network) for discrete action spaces.
    """

    def __init__(
        self,
        env,
        algorithm: str = 'PPO',
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        gamma: float = 0.99,
        verbose: int = 1
    ):
        """
        Initialize the RL agent.

        Args:
            env: Gym environment
            algorithm: 'PPO' or 'DQN'
            learning_rate: Learning rate for the optimizer
            n_steps: Number of steps to run for each environment per update
            batch_size: Minibatch size
            gamma: Discount factor
            verbose: Verbosity level
        """
        self.env = env
        self.algorithm = algorithm
        self.verbose = verbose

        # Wrap environment
        self.wrapped_env = DummyVecEnv([lambda: Monitor(env)])

        # Initialize model
        if algorithm == 'PPO':
            self.model = PPO(
                'MlpPolicy',
                self.wrapped_env,
                learning_rate=learning_rate,
                n_steps=n_steps,
                batch_size=batch_size,
                gamma=gamma,
                verbose=verbose,
                tensorboard_log="./tensorboard_logs/"
            )
        elif algorithm == 'DQN':
            self.model = DQN(
                'MlpPolicy',
                self.wrapped_env,
                learning_rate=learning_rate,
                batch_size=batch_size,
                gamma=gamma,
                verbose=verbose,
                tensorboard_log="./tensorboard_logs/"
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        print(f"✓ Initialized {algorithm} agent")

    def train(
        self,
        total_timesteps: int = 100000,
        eval_freq: int = 5000,
        save_path: str = './models/icu_agent',
        monitor_fairness: bool = True
    ):
        """
        Train the RL agent.

        Args:
            total_timesteps: Total number of training steps
            eval_freq: Frequency of evaluation
            save_path: Path to save the trained model
            monitor_fairness: Whether to monitor fairness during training
        """
        print(f"\nTraining {self.algorithm} agent...")
        print(f"Total timesteps: {total_timesteps}")
        print(f"Evaluation frequency: {eval_freq}")

        # Setup callbacks
        callbacks = []

        # Evaluation callback
        eval_env = DummyVecEnv([lambda: Monitor(self.env)])
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=save_path,
            log_path='./logs/',
            eval_freq=eval_freq,
            deterministic=True,
            render=False,
            verbose=self.verbose
        )
        callbacks.append(eval_callback)

        # Fairness monitoring callback
        if monitor_fairness:
            fairness_callback = FairnessMonitorCallback(
                check_freq=eval_freq,
                verbose=self.verbose
            )
            callbacks.append(fairness_callback)

        # Train the model
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks
        )

        print(f"\n✓ Training complete!")
        print(f"Model saved to: {save_path}")

    def evaluate(
        self,
        n_episodes: int = 10,
        render: bool = False
    ) -> Dict:
        """
        Evaluate the trained agent.

        Args:
            n_episodes: Number of episodes to evaluate
            render: Whether to render the environment

        Returns:
            Dictionary of evaluation metrics
        """
        print(f"\nEvaluating agent over {n_episodes} episodes...")

        episode_rewards = []
        episode_lengths = []
        all_metrics = []

        for episode in range(n_episodes):
            obs = self.env.reset()
            done = False
            episode_reward = 0
            episode_length = 0

            while not done:
                # Get action from model
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, info = self.env.step(action)

                episode_reward += reward
                episode_length += 1

                if render:
                    self.env.render()

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)

            if 'metrics' in info:
                all_metrics.append(info['metrics'])

            if self.verbose > 0:
                print(f"  Episode {episode+1}: Reward={episode_reward:.2f}, Length={episode_length}")

        # Compile evaluation results
        results = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'episodes': n_episodes,
        }

        # Aggregate metrics
        if all_metrics:
            aggregated_metrics = self._aggregate_metrics(all_metrics)
            results['aggregated_metrics'] = aggregated_metrics

        # Get fairness metrics
        fairness_metrics = self.env.get_fairness_metrics()
        if fairness_metrics:
            results['fairness_metrics'] = fairness_metrics

        print(f"\n{'='*60}")
        print("EVALUATION RESULTS")
        print(f"{'='*60}")
        print(f"Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
        print(f"Mean Episode Length: {results['mean_length']:.2f}")

        if 'aggregated_metrics' in results:
            print(f"\nPerformance Metrics:")
            for key, value in results['aggregated_metrics'].items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value:.2f}")

        if 'fairness_metrics' in results:
            print(f"\nFairness Metrics:")
            print(f"  {fairness_metrics}")

        print(f"{'='*60}\n")

        return results

    def _aggregate_metrics(self, metrics_list: list) -> Dict:
        """
        Aggregate metrics across episodes.

        Args:
            metrics_list: List of metric dictionaries

        Returns:
            Aggregated metrics
        """
        aggregated = {}

        # Get all keys
        all_keys = set()
        for metrics in metrics_list:
            all_keys.update(metrics.keys())

        for key in all_keys:
            values = []
            for metrics in metrics_list:
                if key in metrics:
                    val = metrics[key]
                    if isinstance(val, (int, float)):
                        values.append(val)
                    elif isinstance(val, list) and val:
                        values.extend(val)

            if values:
                aggregated[f'mean_{key}'] = np.mean(values)
                aggregated[f'std_{key}'] = np.std(values)

        return aggregated

    def save(self, path: str):
        """
        Save the trained model.

        Args:
            path: Path to save the model
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"✓ Model saved to: {path}")

    def load(self, path: str):
        """
        Load a trained model.

        Args:
            path: Path to the saved model
        """
        if self.algorithm == 'PPO':
            self.model = PPO.load(path, env=self.wrapped_env)
        elif self.algorithm == 'DQN':
            self.model = DQN.load(path, env=self.wrapped_env)

        print(f"✓ Model loaded from: {path}")

    def predict(self, observation):
        """
        Get action prediction for a given observation.

        Args:
            observation: Current state observation

        Returns:
            Predicted action and additional info
        """
        return self.model.predict(observation, deterministic=True)


class BaselineAgent:
    """
    Baseline policy for comparison (rule-based).

    Uses simple heuristics:
    - Prioritize by severity score
    - Then by wait time
    - No learning, deterministic policy

    This provides a benchmark to measure RL agent performance.
    """

    def __init__(self, env):
        """
        Initialize baseline agent.

        Args:
            env: Gym environment
        """
        self.env = env

    def predict(self, observation):
        """
        Get action using rule-based policy.

        Args:
            observation: Current state (not used by rule-based policy)

        Returns:
            Action (index of patient to admit)
        """
        # Access environment's waiting queue
        waiting_queue = self.env.waiting_queue

        if not waiting_queue:
            return 0, None  # No action

        # Rule: Admit highest severity patient with longest wait time
        scores = []
        for i, patient in enumerate(waiting_queue):
            # Score = severity * 10 + wait_time_hours
            score = patient['severity_score'] * 10 + patient['wait_time_hours']
            scores.append((score, i))

        # Get patient with highest score
        scores.sort(reverse=True)
        best_patient_idx = scores[0][1]

        return best_patient_idx, None

    def evaluate(self, n_episodes: int = 10) -> Dict:
        """
        Evaluate baseline agent.

        Args:
            n_episodes: Number of episodes

        Returns:
            Evaluation metrics
        """
        episode_rewards = []

        for episode in range(n_episodes):
            obs = self.env.reset()
            done = False
            episode_reward = 0

            while not done:
                action, _ = self.predict(obs)
                obs, reward, done, info = self.env.step(action)
                episode_reward += reward

            episode_rewards.append(episode_reward)

        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'agent_type': 'baseline'
        }
