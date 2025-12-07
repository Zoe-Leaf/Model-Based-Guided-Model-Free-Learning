import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression

from models import HybridModel, MoranModel
from utils import simulate_data, compute_stay_probability


def simulate_model_behavior(model_class, params, n_simulations=50, n_trials=200):
    """Simulate multiple runs for one model."""
    all_simulations = []
    for sim in range(n_simulations):
        if (sim + 1) % 10 == 0:
            print(f"  sim {sim+1}/{n_simulations}")
        data = simulate_data(model_class, params, n_trials)
        data['simulation'] = sim
        all_simulations.append(data)
    return all_simulations


def compute_stay_probabilities(simulations):
    """Compute stay probabilities for each simulation."""
    results = []
    for data in simulations:
        choices = data['choices']
        rewards = data['rewards']
        states = data['states']
        common = (choices == states)
        stay_probs = compute_stay_probability(choices, rewards, states, common)
        result = {
            'simulation': data['simulation'],
            **stay_probs
        }
        results.append(result)
    return pd.DataFrame(results)


def logistic_regression_analysis(simulations):
    """Run stay-behavior logistic regression."""
    all_data = []
    for data in simulations:
        choices = data['choices']
        rewards = data['rewards']
        states = data['states']
        n_trials = len(choices)
        common = (choices == states).astype(int)
        for t in range(n_trials - 1):
            stay = int(choices[t] == choices[t+1])
            reward = int(rewards[t])
            transition = int(common[t])
            all_data.append({
                'stay': stay,
                'reward': reward,
                'transition': transition,
                'reward_x_transition': reward * transition
            })
    df = pd.DataFrame(all_data)
    X = df[['reward', 'transition', 'reward_x_transition']].values
    y = df['stay'].values
    model = LogisticRegression(fit_intercept=True, max_iter=1000)
    model.fit(X, y)
    coefficients = {
        'intercept': model.intercept_[0],
        'reward': model.coef_[0][0],
        'transition': model.coef_[0][1],
        'reward_x_transition': model.coef_[0][2]
    }
    return coefficients, df


def compare_behavioral_signatures():
    """Compare Hybrid and Moran behavioral signatures."""
    params = [0.5, 5.0, 0.5, 0.5]
    n_simulations = 50
    n_trials = 200
    results = {}
    for model_name, model_class in [
        ('Hybrid', HybridModel),
        ('Moran', MoranModel)
    ]:
        print(f"\n{model_name}")
        simulations = simulate_model_behavior(model_class, params, n_simulations, n_trials)
        df_stay = compute_stay_probabilities(simulations)
        coefficients, df_logistic = logistic_regression_analysis(simulations)
        results[model_name] = {
            'stay_probabilities': df_stay,
            'logistic_coefficients': coefficients,
            'logistic_data': df_logistic
        }
        print("Stay probabilities (mean ± sd):")
        for col in ['rewarded_common', 'rewarded_rare', 'unrewarded_common', 'unrewarded_rare']:
            mean_val = df_stay[col].mean()
            std_val = df_stay[col].std()
            print(f"  {col:20s}: {mean_val:.3f} ± {std_val:.3f}")
        print("Logistic coefficients:")
        for coef_name, coef_val in coefficients.items():
            print(f"  {coef_name:25s}: {coef_val:.3f}")
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    for model_name, data in results.items():
        df_stay = data['stay_probabilities']
        df_stay['model'] = model_name
        output_file = output_dir / f'behavior_stay_probabilities_{model_name.lower()}.csv'
        df_stay.to_csv(output_file, index=False)
    coef_data = []
    for model_name, data in results.items():
        coef_row = {'model': model_name, **data['logistic_coefficients']}
        coef_data.append(coef_row)
    df_coef = pd.DataFrame(coef_data)
    output_file = output_dir / 'behavior_logistic_coefficients.csv'
    df_coef.to_csv(output_file, index=False)
    print(f"\nSaved coefficients to {output_file}")
    visualize_behavioral_signatures(results, output_dir)
    return results


def visualize_behavioral_signatures(results, output_dir):
    """Plot logistic regression coefficients."""
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    coef_names = ['reward', 'transition', 'reward_x_transition']
    coef_labels = ['Reward\n(MF)', 'Transition\n(MB)', 'Reward ×\nTransition\n(MB/MF)']
    x = np.arange(len(coef_names))
    width = 0.35
    for i, (model_name, data) in enumerate(results.items()):
        coefficients = data['logistic_coefficients']
        values = [coefficients[name] for name in coef_names]
        offset = width * (i - 0.5)
        ax.bar(x + offset, values, width, label=model_name, alpha=0.8)
    ax.set_ylabel('Coefficient')
    ax.set_xlabel('Predictor')
    ax.set_title('Logistic Regression Coefficients')
    ax.set_xticks(x)
    ax.set_xticklabels(coef_labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=0.8)

    plt.tight_layout()
    plt.savefig(output_dir / 'behavior_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved figure to {output_dir / 'behavior_comparison.png'}")
    plt.close()


def main():
    """Entry point for behavior comparison."""
    print("\nRun behavior comparison")
    np.random.seed(42)
    results = compare_behavioral_signatures()
    print("\nBehavior comparison done. See results/ for outputs.")
    return results


if __name__ == "__main__":
    main()