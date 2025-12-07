import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from models import neg_log_likelihood_hybrid, neg_log_likelihood_moran
from data_loader import TwoStepDataLoader
from utils import fit_model, time_holdout_validation, compute_model_comparison_metrics


def fit_all_subjects(dataset='magic_carpet', file_type='game'):
    """Fit all subjects for a dataset."""
    print(f"\nFit dataset: {dataset} ({file_type})")
    loader = TwoStepDataLoader(dataset, data_root='..')
    all_data = loader.load_all_subjects(file_type)
    print(f"Loaded {len(all_data)} subjects")
    models = {
        'Hybrid': neg_log_likelihood_hybrid,
        'Moran': neg_log_likelihood_moran
    }
    bounds = [(0, 1), (0, 20), (0, 1), (0, 1)]
    all_results = []
    for subject_data in tqdm(all_data, desc="fitting"):
        subject_id = subject_data['subject_id']
        n_trials = subject_data['n_trials']
        if n_trials < 50:
            print(f"  skip {subject_id}: too few trials ({n_trials})")
            continue
        for model_name, nll_func in models.items():
            try:
                fit_result = fit_model(
                    nll_func,
                    subject_data,
                    bounds,
                    method='differential_evolution',
                    n_repeats=1,
                )
                result = {
                    'subject_id': subject_id,
                    'dataset': dataset,
                    'file_type': file_type,
                    'model': model_name,
                    'n_trials': n_trials,
                    'nll': fit_result['nll'],
                    'aic': fit_result['aic'],
                    'bic': fit_result['bic'],
                    'alpha': fit_result['params'][0],
                    'beta': fit_result['params'][1],
                    'w': fit_result['params'][2],
                    'lam': fit_result['params'][3],
                }
                all_results.append(result)
            except Exception as exc:
                print(f"  {subject_id} {model_name} failed: {exc}")
    df_results = pd.DataFrame(all_results)
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f'fitting_{dataset}_{file_type}.csv'
    df_results.to_csv(output_file, index=False)
    print(f"Saved fits to {output_file}")
    for model_name in models.keys():
        subset = df_results[df_results['model'] == model_name]
        print(f"\nModel: {model_name}")
        print(f"  subjects: {len(subset)}")
        print(f"  mean NLL: {subset['nll'].mean():.2f} ± {subset['nll'].std():.2f}")
        print(f"  mean AIC: {subset['aic'].mean():.2f} ± {subset['aic'].std():.2f}")
        print(f"  mean BIC: {subset['bic'].mean():.2f} ± {subset['bic'].std():.2f}")
        print("  params (mean ± sd):")
        print(f"    alpha: {subset['alpha'].mean():.3f} ± {subset['alpha'].std():.3f}")
        print(f"    beta:  {subset['beta'].mean():.3f} ± {subset['beta'].std():.3f}")
        print(f"    w:     {subset['w'].mean():.3f} ± {subset['w'].std():.3f}")
        print(f"    lam:   {subset['lam'].mean():.3f} ± {subset['lam'].std():.3f}")

    return df_results


def cross_validate_all_subjects(dataset='magic_carpet', file_type='game'):
    """Time-series holdout validation for all subjects."""
    print(f"\nCross-validate: {dataset} ({file_type})")
    loader = TwoStepDataLoader(dataset, data_root='..')
    all_data = loader.load_all_subjects(file_type)
    print(f"Loaded {len(all_data)} subjects")
    models = {
        'Hybrid': neg_log_likelihood_hybrid,
        'Moran': neg_log_likelihood_moran
    }
    bounds = [(0, 1), (0, 20), (0, 1), (0, 1)]
    all_results = []
    for subject_data in tqdm(all_data, desc="crossval"):
        subject_id = subject_data['subject_id']
        n_trials = subject_data['n_trials']
        if n_trials < 100:
            continue
        for model_name, nll_func in models.items():
            try:
                cv_result = time_holdout_validation(
                    nll_func,
                    subject_data,
                    bounds,
                    train_ratio=0.8,
                    method='differential_evolution',
                )
                result = {
                    'subject_id': subject_id,
                    'dataset': dataset,
                    'file_type': file_type,
                    'model': model_name,
                    'n_trials': n_trials,
                    'train_nll': cv_result['train_nll'],
                    'test_nll': cv_result['test_nll'],
                    'train_size': cv_result['train_size'],
                    'test_size': cv_result['test_size'],
                }
                all_results.append(result)
            except Exception as exc:
                print(f"  {subject_id} {model_name} cv failed: {exc}")
    df_results = pd.DataFrame(all_results)
    output_dir = Path('results')
    output_file = output_dir / f'crossval_{dataset}_{file_type}.csv'
    df_results.to_csv(output_file, index=False)
    print(f"Saved crossval to {output_file}")
    for model_name in models.keys():
        subset = df_results[df_results['model'] == model_name]
        print(f"\nModel: {model_name}")
        print(f"  subjects: {len(subset)}")
        print(f"  train NLL: {subset['train_nll'].mean():.2f} ± {subset['train_nll'].std():.2f}")
        print(f"  test NLL: {subset['test_nll'].mean():.2f} ± {subset['test_nll'].std():.2f}")
        print(f"  overfit gap: {(subset['test_nll'] - subset['train_nll']).mean():.2f}")

    return df_results


def visualize_fitting_results(df_fitting, df_crossval, output_dir):
    """Plot AIC/BIC distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    df_pivot = df_fitting.pivot_table(index='subject_id', columns='model', values='aic')
    for model in df_pivot.columns:
        ax.hist(df_pivot[model], bins=20, alpha=0.6, label=model)
    ax.set_xlabel('AIC')
    ax.set_ylabel('Count')
    ax.set_title('AIC Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax = axes[1]
    df_pivot = df_fitting.pivot_table(index='subject_id', columns='model', values='bic')
    for model in df_pivot.columns:
        ax.hist(df_pivot[model], bins=20, alpha=0.6, label=model)
    ax.set_xlabel('BIC')
    ax.set_ylabel('Count')
    ax.set_title('BIC Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    dataset = df_fitting['dataset'].iloc[0]
    file_type = df_fitting['file_type'].iloc[0]
    plt.savefig(output_dir / f'fitting_results_{dataset}_{file_type}.png', dpi=300, bbox_inches='tight')
    print(f"Saved figure to {output_dir / f'fitting_results_{dataset}_{file_type}.png'}")
    plt.close()


def main():
    """Run empirical fitting pipeline."""
    print("\nRun empirical fitting")
    np.random.seed(42)
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    datasets = [
        ('magic_carpet', 'game'),
        ('spaceship', 'main')
    ]
    for dataset, file_type in datasets:
        print(f"\n--- {dataset} ({file_type}) ---")
        try:
            df_fitting = fit_all_subjects(dataset, file_type)
            df_crossval = cross_validate_all_subjects(dataset, file_type)
            visualize_fitting_results(df_fitting, df_crossval, output_dir)
        except Exception as e:
            import traceback
            print(f"Error for {dataset} ({file_type}): {e}")
            traceback.print_exc()
    print("\nEmpirical fitting done. See results/ for outputs.")


if __name__ == "__main__":
    main()