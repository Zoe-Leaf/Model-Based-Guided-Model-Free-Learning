import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from models import HybridModel, MoranModel, neg_log_likelihood_hybrid, neg_log_likelihood_moran
from utils import simulate_data, fit_model
from data_loader import load_dataset


def compute_bic_approximation(nll, n_params, n_trials):
    """Approximate log evidence via BIC."""
    bic = n_params * np.log(n_trials) + 2 * nll
    return -bic / 2


def compute_laplace_approximation(nll_func, data, fitted_params, bounds):
    """Laplace approximation for log evidence."""
    choices = data['choices']
    states = data['states']
    rewards = data['rewards']
    n_params = len(fitted_params)
    n_trials = len(choices)
    hessian = compute_hessian(nll_func, fitted_params, choices, states, rewards)
    nll_map = nll_func(fitted_params, choices, states, rewards)
    log_likelihood = -nll_map
    log_prior = compute_log_prior(fitted_params, bounds)
    try:
        eigenvalues = np.linalg.eigvals(hessian)
        if np.any(eigenvalues <= 0):
            hessian = np.diag(np.maximum(np.diag(hessian), 1e-6))
        sign, log_det = np.linalg.slogdet(hessian)
        if sign <= 0:
            print("  Hessian not PD, use BIC fallback")
            return compute_bic_approximation(nll_map, n_params, n_trials)
        log_evidence = (
            log_likelihood
            + log_prior
            + (n_params / 2) * np.log(2 * np.pi)
            - 0.5 * log_det
        )
    except Exception:
        print("  Laplace failed, use BIC fallback")
        return compute_bic_approximation(nll_map, n_params, n_trials)
    return log_evidence


def compute_hessian(nll_func, params, choices, states, rewards, eps=1e-5):
    """Numerical Hessian for the negative log-likelihood."""
    n_params = len(params)
    hessian = np.zeros((n_params, n_params))
    for i in range(n_params):
        for j in range(i, n_params):
            params_pp = params.copy()
            params_pm = params.copy()
            params_mp = params.copy()
            params_mm = params.copy()
            params_pp[i] += eps
            params_pp[j] += eps
            params_pm[i] += eps
            params_pm[j] -= eps
            params_mp[i] -= eps
            params_mp[j] += eps
            params_mm[i] -= eps
            params_mm[j] -= eps
            f_pp = nll_func(params_pp, choices, states, rewards)
            f_pm = nll_func(params_pm, choices, states, rewards)
            f_mp = nll_func(params_mp, choices, states, rewards)
            f_mm = nll_func(params_mm, choices, states, rewards)
            hessian[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * eps * eps)
            hessian[j, i] = hessian[i, j]
    return hessian


def compute_log_prior(params, bounds):
    log_prior = 0
    for param, (low, high) in zip(params, bounds):
        if low <= param <= high:
            log_prior += -np.log(high - low)
        else:
            return -np.inf
    return log_prior


def compute_bayes_factor(log_evidence1, log_evidence2):
    """Bayes factor from two log evidences."""
    log_bf = log_evidence1 - log_evidence2
    return np.exp(log_bf), log_bf


def interpret_bayes_factor(bf):
    log_bf = np.log(bf) if bf > 0 else -np.inf
    if log_bf > 5:
        return "Very strong for M1"
    if log_bf > 3:
        return "Strong for M1"
    if log_bf > 1:
        return "Positive for M1"
    if log_bf > -1:
        return "Weak"
    if log_bf > -3:
        return "Positive for M2"
    if log_bf > -5:
        return "Strong for M2"
    return "Very strong for M2"


def compute_model_posterior(log_evidences, prior_probs=None):
    """Posterior over models given log evidences."""
    if prior_probs is None:
        prior_probs = np.ones(len(log_evidences)) / len(log_evidences)
    log_unnorm = log_evidences + np.log(prior_probs)
    max_log = np.max(log_unnorm)
    posterior = np.exp(log_unnorm - max_log)
    posterior /= posterior.sum()
    return posterior


def run_bayesian_model_selection_simulated():
    """Model selection on simulated datasets."""
    print("\n=== Simulated model selection ===")
    test_params = [0.5, 5.0, 0.5, 0.5]
    bounds = [(0, 1), (0, 20), (0, 1), (0, 1)]
    n_trials = 200
    n_simulations = 20
    results = []
    for gen_model_name, gen_model_class in [('Hybrid', HybridModel), ('Moran', MoranModel)]:
        print(f"\nGenerator: {gen_model_name}")
        for sim in range(n_simulations):
            print(f"  sim {sim+1}/{n_simulations}")
            np.random.seed(42 + sim)
            data = simulate_data(gen_model_class, test_params, n_trials)
            model_evidences = {}
            for fit_model_name, fit_nll_func in [
                ('Hybrid', neg_log_likelihood_hybrid),
                ('Moran', neg_log_likelihood_moran),
            ]:
                fit_result = fit_model(fit_nll_func, data, bounds, method='differential_evolution')
                log_evidence_bic = compute_bic_approximation(
                    fit_result['nll'], fit_result['n_params'], fit_result['n_trials']
                )
                log_evidence_laplace = compute_laplace_approximation(
                    fit_nll_func, data, fit_result['params'], bounds
                )
                model_evidences[fit_model_name] = {
                    'bic': log_evidence_bic,
                    'laplace': log_evidence_laplace,
                    'nll': fit_result['nll'],
                    'params': fit_result['params'],
                }
            bf_bic, log_bf_bic = compute_bayes_factor(
                model_evidences['Hybrid']['bic'], model_evidences['Moran']['bic']
            )
            bf_laplace, log_bf_laplace = compute_bayes_factor(
                model_evidences['Hybrid']['laplace'], model_evidences['Moran']['laplace']
            )
            posterior_probs_bic = compute_model_posterior(
                [model_evidences['Hybrid']['bic'], model_evidences['Moran']['bic']]
            )
            posterior_probs_laplace = compute_model_posterior(
                [model_evidences['Hybrid']['laplace'], model_evidences['Moran']['laplace']]
            )
            results.append({
                'simulation': sim,
                'generating_model': gen_model_name,
                'log_evidence_hybrid_bic': model_evidences['Hybrid']['bic'],
                'log_evidence_moran_bic': model_evidences['Moran']['bic'],
                'log_evidence_hybrid_laplace': model_evidences['Hybrid']['laplace'],
                'log_evidence_moran_laplace': model_evidences['Moran']['laplace'],
                'log_bf_bic': log_bf_bic,
                'log_bf_laplace': log_bf_laplace,
                'bf_bic': bf_bic,
                'bf_laplace': bf_laplace,
                'posterior_hybrid_bic': posterior_probs_bic[0],
                'posterior_moran_bic': posterior_probs_bic[1],
                'posterior_hybrid_laplace': posterior_probs_laplace[0],
                'posterior_moran_laplace': posterior_probs_laplace[1],
                'correct_bic': (gen_model_name == 'Hybrid' and posterior_probs_bic[0] > 0.5)
                or (gen_model_name == 'Moran' and posterior_probs_bic[1] > 0.5),
                'correct_laplace': (gen_model_name == 'Hybrid' and posterior_probs_laplace[0] > 0.5)
                or (gen_model_name == 'Moran' and posterior_probs_laplace[1] > 0.5),
            })
            print(f"    BIC log BF {log_bf_bic:.2f} ({interpret_bayes_factor(bf_bic)})")
            print(f"    Laplace log BF {log_bf_laplace:.2f} ({interpret_bayes_factor(bf_laplace)})")
    df_results = pd.DataFrame(results)
    print("\nSimulated data summary")
    for gen_model in ['Hybrid', 'Moran']:
        subset = df_results[df_results['generating_model'] == gen_model]
        print(f"\nGenerated by {gen_model}")
        print(f"  BIC accuracy: {subset['correct_bic'].mean()*100:.1f}%")
        print(f"  BIC log BF: {subset['log_bf_bic'].mean():.2f} ± {subset['log_bf_bic'].std():.2f}")
        print(f"  Laplace accuracy: {subset['correct_laplace'].mean()*100:.1f}%")
        print(f"  Laplace log BF: {subset['log_bf_laplace'].mean():.2f} ± {subset['log_bf_laplace'].std():.2f}")
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / 'bayesian_model_selection_simulated.csv'
    df_results.to_csv(output_file, index=False)
    print(f"\nSaved simulated results to {output_file}")
    visualize_bayesian_selection_simulated(df_results, output_dir)
    return df_results


def run_bayesian_model_selection_real_data(dataset='spaceship'):
    """Model selection on real datasets."""
    print(f"\n=== Real data: {dataset} ===")
    if dataset == 'spaceship':
        subjects_data_list = load_dataset('spaceship', 'main', data_root='..')
    elif dataset == 'magic_carpet':
        subjects_data_list = load_dataset('magic_carpet', 'game', data_root='..')
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    bounds = [(0, 1), (0, 20), (0, 1), (0, 1)]
    all_results = []
    for subject_data in subjects_data_list:
        subject_id = subject_data['subject_id']
        data = {
            'choices': subject_data['choices'],
            'states': subject_data['states'],
            'rewards': subject_data['rewards'],
        }
        print(f"\nSubject {subject_id}")
        model_evidences = {}
        for model_name, nll_func in [
            ('Hybrid', neg_log_likelihood_hybrid),
            ('Moran', neg_log_likelihood_moran),
        ]:
            fit_result = fit_model(nll_func, data, bounds, method='differential_evolution')
            log_evidence_bic = compute_bic_approximation(
                fit_result['nll'], fit_result['n_params'], fit_result['n_trials']
            )
            log_evidence_laplace = compute_laplace_approximation(
                nll_func, data, fit_result['params'], bounds
            )
            model_evidences[model_name] = {
                'bic': log_evidence_bic,
                'laplace': log_evidence_laplace,
                'nll': fit_result['nll'],
                'aic': fit_result['aic'],
                'bic_value': fit_result['bic'],
                'params': fit_result['params'],
            }
            print(f"  {model_name} NLL {fit_result['nll']:.2f}")
            print(f"  log evidence (BIC) {log_evidence_bic:.2f}")
            print(f"  log evidence (Laplace) {log_evidence_laplace:.2f}")
        bf_bic, log_bf_bic = compute_bayes_factor(
            model_evidences['Hybrid']['bic'], model_evidences['Moran']['bic']
        )
        bf_laplace, log_bf_laplace = compute_bayes_factor(
            model_evidences['Hybrid']['laplace'], model_evidences['Moran']['laplace']
        )
        posterior_probs_bic = compute_model_posterior(
            [model_evidences['Hybrid']['bic'], model_evidences['Moran']['bic']]
        )
        posterior_probs_laplace = compute_model_posterior(
            [model_evidences['Hybrid']['laplace'], model_evidences['Moran']['laplace']]
        )
        print("  Bayes factors (Hybrid vs Moran):")
        print(f"    BIC log BF {log_bf_bic:.2f} ({interpret_bayes_factor(bf_bic)})")
        print(f"    Laplace log BF {log_bf_laplace:.2f} ({interpret_bayes_factor(bf_laplace)})")
        print("  Posterior:")
        print(f"    BIC: Hybrid {posterior_probs_bic[0]:.3f}, Moran {posterior_probs_bic[1]:.3f}")
        print(f"    Laplace: Hybrid {posterior_probs_laplace[0]:.3f}, Moran {posterior_probs_laplace[1]:.3f}")
        all_results.append({
            'subject_id': subject_id,
            'dataset': dataset,
            'n_trials': len(data['choices']),
            'nll_hybrid': model_evidences['Hybrid']['nll'],
            'nll_moran': model_evidences['Moran']['nll'],
            'aic_hybrid': model_evidences['Hybrid']['aic'],
            'aic_moran': model_evidences['Moran']['aic'],
            'log_evidence_hybrid_bic': model_evidences['Hybrid']['bic'],
            'log_evidence_moran_bic': model_evidences['Moran']['bic'],
            'log_evidence_hybrid_laplace': model_evidences['Hybrid']['laplace'],
            'log_evidence_moran_laplace': model_evidences['Moran']['laplace'],
            'log_bf_bic': log_bf_bic,
            'log_bf_laplace': log_bf_laplace,
            'bf_bic': bf_bic,
            'bf_laplace': bf_laplace,
            'posterior_hybrid_bic': posterior_probs_bic[0],
            'posterior_moran_bic': posterior_probs_bic[1],
            'posterior_hybrid_laplace': posterior_probs_laplace[0],
            'posterior_moran_laplace': posterior_probs_laplace[1],
            'winner_bic': 'Hybrid' if posterior_probs_bic[0] > 0.5 else 'Moran',
            'winner_laplace': 'Hybrid' if posterior_probs_laplace[0] > 0.5 else 'Moran',
        })
    df_results = pd.DataFrame(all_results)
    print(f"\nSummary for {dataset}")
    print("  BIC winners:", (df_results['winner_bic'] == 'Hybrid').sum(), "Hybrid /",
          (df_results['winner_bic'] == 'Moran').sum(), "Moran")
    print("  Laplace winners:", (df_results['winner_laplace'] == 'Hybrid').sum(), "Hybrid /",
          (df_results['winner_laplace'] == 'Moran').sum(), "Moran")
    print(f"  Mean BIC log BF: {df_results['log_bf_bic'].mean():.2f} ± {df_results['log_bf_bic'].std():.2f}")
    print(f"  Mean Laplace log BF: {df_results['log_bf_laplace'].mean():.2f} ± {df_results['log_bf_laplace'].std():.2f}")
    output_dir = Path('results')
    output_file = output_dir / f'bayesian_model_selection_{dataset}.csv'
    df_results.to_csv(output_file, index=False)
    print(f"Saved real-data results to {output_file}")
    visualize_bayesian_selection_real_data(df_results, output_dir, dataset)
    return df_results


def visualize_bayesian_selection_simulated(df, output_dir):
    """Plot simulated model selection diagnostics."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    methods = ['bic', 'laplace']
    method_names = ['BIC Approximation', 'Laplace Approximation']
    for i, (method, method_name) in enumerate(zip(methods, method_names)):
        ax = axes[i, 0]
        for gen_model in ['Hybrid', 'Moran']:
            subset = df[df['generating_model'] == gen_model]
            ax.hist(subset[f'log_bf_{method}'], alpha=0.6, label=f'Gen {gen_model}', bins=15)
        ax.axvline(0, color='k', linestyle='--', linewidth=1, alpha=0.5)
        ax.set_xlabel('log Bayes Factor (Hybrid vs Moran)')
        ax.set_ylabel('Frequency')
        ax.set_title(f'{method_name}: log BF')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax = axes[i, 1]
        data_to_plot = []
        labels = []
        colors = []
        for gen_model in ['Hybrid', 'Moran']:
            subset = df[df['generating_model'] == gen_model]
            data_to_plot.append(subset[f'posterior_hybrid_{method}'].values)
            labels.append(f'Gen {gen_model}')
            colors.append('lightblue' if gen_model == 'Hybrid' else 'lightcoral')
        bp = ax.boxplot(data_to_plot, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        ax.axhline(0.5, color='k', linestyle='--', linewidth=1, alpha=0.5)
        ax.set_ylabel('Posterior P(Hybrid)')
        ax.set_title(f'{method_name}: Posterior')
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'bayesian_model_selection_simulated.png', dpi=300, bbox_inches='tight')
    print(f"Saved simulated plots to {output_dir / 'bayesian_model_selection_simulated.png'}")
    plt.close()


def visualize_bayesian_selection_real_data(df, output_dir, dataset):
    """Plot real-data model selection diagnostics."""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    methods = ['bic', 'laplace']
    method_names = ['BIC Approximation', 'Laplace Approximation']
    for i, (method, method_name) in enumerate(zip(methods, method_names)):
        ax = fig.add_subplot(gs[0, i])
        log_bf = df[f'log_bf_{method}'].values
        ax.hist(log_bf, bins=20, alpha=0.7, edgecolor='black')
        ax.axvline(0, color='r', linestyle='--', linewidth=2, label='No preference')
        ax.axvline(np.median(log_bf), color='b', linestyle='-', linewidth=2, label=f'Median {np.median(log_bf):.2f}')
        ax.set_xlabel('log Bayes Factor (Hybrid vs Moran)')
        ax.set_ylabel('Subjects')
        ax.set_title(f'{method_name}: log BF')
        ax.legend()
        ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(gs[0, 2])
    winners_bic = df['winner_bic'].value_counts()
    winners_laplace = df['winner_laplace'].value_counts()
    x = np.arange(2)
    width = 0.35
    ax.bar(x - width/2, [winners_bic.get('Hybrid', 0), winners_bic.get('Moran', 0)], width, label='BIC', alpha=0.8)
    ax.bar(x + width/2, [winners_laplace.get('Hybrid', 0), winners_laplace.get('Moran', 0)], width, label='Laplace', alpha=0.8)
    ax.set_ylabel('Subjects')
    ax.set_title('Winning model count')
    ax.set_xticks(x)
    ax.set_xticklabels(['Hybrid', 'Moran'])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    for i, (method, method_name) in enumerate(zip(methods, method_names)):
        ax = fig.add_subplot(gs[1, i])
        posterior_hybrid = df[f'posterior_hybrid_{method}'].values
        posterior_moran = df[f'posterior_moran_{method}'].values
        ax.scatter(posterior_hybrid, posterior_moran, alpha=0.6, s=50)
        ax.plot([0, 1], [1, 0], 'k--', alpha=0.5)
        ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5)
        ax.axvline(0.5, color='gray', linestyle=':', alpha=0.5)
        ax.set_xlabel('P(Hybrid|Data)')
        ax.set_ylabel('P(Moran|Data)')
        ax.set_title(f'{method_name}: Posteriors')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(gs[1, 2])
    for method, method_name in zip(methods, method_names):
        posterior_hybrid = df[f'posterior_hybrid_{method}'].values
        ax.hist(posterior_hybrid, bins=20, alpha=0.5, label=method_name)
    ax.axvline(0.5, color='k', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_xlabel('Posterior P(Hybrid)')
    ax.set_ylabel('Subjects')
    ax.set_title('Posterior distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax = fig.add_subplot(gs[2, :])
    subjects = df['subject_id'].values
    log_evidence_hybrid_bic = df['log_evidence_hybrid_bic'].values
    log_evidence_moran_bic = df['log_evidence_moran_bic'].values
    x = np.arange(len(subjects))
    width = 0.35
    ax.bar(x - width/2, log_evidence_hybrid_bic, width, label='Hybrid', alpha=0.8, color='steelblue')
    ax.bar(x + width/2, log_evidence_moran_bic, width, label='Moran', alpha=0.8, color='coral')
    ax.set_xlabel('Subject')
    ax.set_ylabel('log Model Evidence (BIC)')
    ax.set_title('Model evidence by subject')
    ax.set_xticks(x)
    ax.set_xticklabels(subjects, rotation=45, ha='right')
    y_min = min(log_evidence_hybrid_bic.min(), log_evidence_moran_bic.min())
    ax.set_ylim([min(y_min, -150), max(log_evidence_hybrid_bic.max(), log_evidence_moran_bic.max()) + 5])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / f'bayesian_model_selection_{dataset}.png', dpi=300, bbox_inches='tight')
    print(f"Saved real-data plots to {output_dir / f'bayesian_model_selection_{dataset}.png'}")
    plt.close()


def main():
    """Run all Bayesian model selection experiments."""
    print("\n=== Bayesian model selection ===")
    np.random.seed(42)
    df_simulated = run_bayesian_model_selection_simulated()
    try:
        df_spaceship = run_bayesian_model_selection_real_data('spaceship')
    except Exception as exc:
        print(f"Spaceship analysis skipped: {exc}")
        df_spaceship = None
    try:
        df_magic = run_bayesian_model_selection_real_data('magic_carpet')
    except Exception as exc:
        print(f"Magic Carpet analysis skipped: {exc}")
        df_magic = None
    print("\nModel selection finished. See results/.")
    return df_simulated, df_spaceship, df_magic


if __name__ == "__main__":
    main()