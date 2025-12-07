import numpy as np
from scipy.optimize import minimize, differential_evolution
import pandas as pd
from sklearn.model_selection import KFold


def fit_model(nll_func, data, bounds, method='differential_evolution', n_repeats=5):
    """Fit parameters for one subject."""
    choices = data['choices']
    states = data['states']
    rewards = data['rewards']
    n_trials = len(choices)
    n_params = len(bounds)
    best_nll = np.inf
    best_params = None
    if method == 'differential_evolution':
        result = differential_evolution(
            lambda params: nll_func(params, choices, states, rewards),
            bounds,
            maxiter=1000,
            seed=42,
            polish=True,
        )
        best_params = result.x
        best_nll = result.fun
    else:
        for _ in range(n_repeats):
            x0 = np.array([np.random.uniform(low, high) for low, high in bounds])
            result = minimize(
                lambda params: nll_func(params, choices, states, rewards),
                x0,
                method='Nelder-Mead',
                options={'maxiter': 1000},
            )
            if result.fun < best_nll:
                best_nll = result.fun
                best_params = result.x
    aic = 2 * n_params + 2 * best_nll
    bic = n_params * np.log(n_trials) + 2 * best_nll
    return {
        'params': best_params,
        'nll': best_nll,
        'aic': aic,
        'bic': bic,
        'n_trials': n_trials,
        'n_params': n_params,
    }


def cross_validate(nll_func, data, bounds, n_folds=5, method='differential_evolution'):
    """K-fold cross-validation."""
    choices = data['choices']
    states = data['states']
    rewards = data['rewards']
    n_trials = len(choices)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    train_nlls = []
    test_nlls = []
    for train_idx, test_idx in kf.split(range(n_trials)):
        train_data = {
            'choices': choices[train_idx],
            'states': states[train_idx],
            'rewards': rewards[train_idx],
        }
        test_data = {
            'choices': choices[test_idx],
            'states': states[test_idx],
            'rewards': rewards[test_idx],
        }
        fit_result = fit_model(nll_func, train_data, bounds, method=method, n_repeats=3)
        train_nlls.append(fit_result['nll'])
        test_nll = nll_func(
            fit_result['params'],
            test_data['choices'],
            test_data['states'],
            test_data['rewards'],
        )
        test_nlls.append(test_nll)
    return {
        'train_nll': np.array(train_nlls),
        'test_nll': np.array(test_nlls),
        'mean_train_nll': np.mean(train_nlls),
        'mean_test_nll': np.mean(test_nlls),
        'std_test_nll': np.std(test_nlls),
    }


def time_holdout_validation(nll_func, data, bounds, train_ratio=0.8, method='differential_evolution'):
    """Time-ordered split validation."""
    choices = data['choices']
    states = data['states']
    rewards = data['rewards']
    n_trials = len(choices)
    split_idx = int(n_trials * train_ratio)
    train_data = {
        'choices': choices[:split_idx],
        'states': states[:split_idx],
        'rewards': rewards[:split_idx],
    }
    test_data = {
        'choices': choices[split_idx:],
        'states': states[split_idx:],
        'rewards': rewards[split_idx:],
    }
    fit_result = fit_model(nll_func, train_data, bounds, method=method)
    test_nll = nll_func(
        fit_result['params'],
        test_data['choices'],
        test_data['states'],
        test_data['rewards'],
    )
    return {
        'train_nll': fit_result['nll'],
        'test_nll': test_nll,
        'params': fit_result['params'],
        'train_size': len(train_data['choices']),
        'test_size': len(test_data['choices']),
    }


def compute_model_comparison_metrics(results_dict):
    """Format model fit metrics into a DataFrame."""
    comparison = []
    for model_name, result in results_dict.items():
        comparison.append({
            'model': model_name,
            'nll': result['nll'],
            'aic': result['aic'],
            'bic': result['bic'],
            'n_params': result['n_params'],
            'n_trials': result['n_trials'],
        })
    df = pd.DataFrame(comparison)
    if len(df) > 0:
        df['delta_aic'] = df['aic'] - df['aic'].min()
        df['delta_bic'] = df['bic'] - df['bic'].min()
        df['aic_weight'] = np.exp(-0.5 * df['delta_aic'])
        df['aic_weight'] /= df['aic_weight'].sum()
    return df


def simulate_data(model_class, params, n_trials=200, transition_prob=None):
    """Simulate a two-step dataset."""
    if transition_prob is None:
        transition_prob = np.array([[0.7, 0.3], [0.3, 0.7]])
    model = model_class(params, transition_prob)
    choices = []
    states = []
    rewards = []
    reward_probs = np.random.uniform(0.25, 0.75, size=2)
    for _ in range(n_trials):
        action, _ = model.simulate_trial()
        p_state1 = transition_prob[action, 1]
        state = 1 if np.random.rand() < p_state1 else 0
        reward = 1 if np.random.rand() < reward_probs[state] else 0
        reward_probs += np.random.normal(0, 0.025, size=2)
        reward_probs = np.clip(reward_probs, 0.25, 0.75)
        model.update(action, state, reward)
        choices.append(action)
        states.append(state)
        rewards.append(reward)
    return {
        'choices': np.array(choices),
        'states': np.array(states),
        'rewards': np.array(rewards),
        'true_params': params,
    }


def parameter_recovery_test(model_class, nll_func, true_params, bounds, n_simulations=10, n_trials=200):
    """Recover parameters from simulated subjects."""
    results = []
    param_names = ['alpha', 'beta', 'w', 'lam']
    for sim in range(n_simulations):
        print(f"Simulation {sim+1}/{n_simulations}...")
        data = simulate_data(model_class, true_params, n_trials)
        fit_result = fit_model(nll_func, data, bounds, method='differential_evolution')
        result = {'simulation': sim, 'n_trials': n_trials, 'nll': fit_result['nll']}
        for i, name in enumerate(param_names):
            result[f'true_{name}'] = true_params[i]
            result[f'recovered_{name}'] = fit_result['params'][i]
            result[f'error_{name}'] = fit_result['params'][i] - true_params[i]
        results.append(result)
    df = pd.DataFrame(results)
    print("\nParameter recovery summary")
    for name in param_names:
        true_val = df[f'true_{name}'].iloc[0]
        mean_recovered = df[f'recovered_{name}'].mean()
        std_recovered = df[f'recovered_{name}'].std()
        mean_error = df[f'error_{name}'].mean()
        std_error = df[f'error_{name}'].std()
        print(f"{name}: true {true_val:.3f}, rec {mean_recovered:.3f} ± {std_recovered:.3f}, error {mean_error:.3f} ± {std_error:.3f}")
    return df


def compute_stay_probability(choices, rewards, states, common_transitions=None):
    """Stay probabilities by reward/transition condition."""
    n_trials = len(choices)
    if common_transitions is None:
        common_transitions = (choices == states)
    stay = np.zeros(n_trials - 1, dtype=bool)
    for t in range(n_trials - 1):
        stay[t] = choices[t] == choices[t + 1]
    conditions = {
        'rewarded_common': [],
        'rewarded_rare': [],
        'unrewarded_common': [],
        'unrewarded_rare': [],
    }
    for t in range(n_trials - 1):
        rewarded = rewards[t] == 1
        common = common_transitions[t]
        if rewarded and common:
            conditions['rewarded_common'].append(stay[t])
        elif rewarded and not common:
            conditions['rewarded_rare'].append(stay[t])
        elif not rewarded and common:
            conditions['unrewarded_common'].append(stay[t])
        else:
            conditions['unrewarded_rare'].append(stay[t])
    stay_probs = {}
    for cond_name, stays in conditions.items():
        stay_probs[cond_name] = np.mean(stays) if len(stays) > 0 else np.nan
    return stay_probs


if __name__ == "__main__":
    print("Utility module ready.")





