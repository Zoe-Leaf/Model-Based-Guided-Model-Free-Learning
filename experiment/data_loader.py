from pathlib import Path
import numpy as np
import pandas as pd


class TwoStepDataLoader:
    """Load two-step task datasets."""

    def __init__(self, dataset='magic_carpet', data_root='..'):
        self.dataset = dataset
        self.data_root = Path(data_root)
        self.data_dir = self.data_root / dataset / 'choices'
        if not self.data_dir.exists():
            raise ValueError(f"Data directory not found: {self.data_dir}")

    def get_subject_ids(self, file_type='game'):
        """Return subject ids for the given split."""
        subject_ids = []
        if self.dataset == 'magic_carpet':
            suffix = f'_{file_type}.csv'
            for file in self.data_dir.glob(f'*{suffix}'):
                subject_id = file.stem.replace(suffix.replace('.csv', ''), '')
                subject_ids.append(subject_id)
        elif self.dataset == 'spaceship':
            if file_type == 'main':
                for file in self.data_dir.glob('*.csv'):
                    if '_practice' not in file.name and '_info' not in file.name:
                        subject_ids.append(file.stem)
            elif file_type == 'practice':
                for file in self.data_dir.glob('*_practice.csv'):
                    subject_ids.append(file.stem.replace('_practice', ''))
        return sorted(subject_ids)

    def load_subject_data(self, subject_id, file_type='game'):
        """Load one subject."""
        if self.dataset == 'magic_carpet':
            return self._load_magic_carpet(subject_id, file_type)
        if self.dataset == 'spaceship':
            return self._load_spaceship(subject_id, file_type)
        raise ValueError(f"Unknown dataset: {self.dataset}")

    def _load_magic_carpet(self, subject_id, file_type='game'):
        filename = f"{subject_id}_{file_type}.csv"
        filepath = self.data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        df = pd.read_csv(filepath)
        choices = (df['choice1'].values - 1).astype(int)
        states = (df['final_state'].values - 1).astype(int)
        rewards = df['reward'].values.astype(float)
        valid_idx = (choices >= 0) & (choices <= 1) & (states >= 0) & (states <= 1)
        return {
            'choices': choices[valid_idx],
            'states': states[valid_idx],
            'rewards': rewards[valid_idx],
            'n_trials': valid_idx.sum(),
            'subject_id': subject_id,
            'dataset': self.dataset,
            'file_type': file_type,
        }

    def _load_spaceship(self, subject_id, file_type='main'):
        if file_type == 'main':
            filename = f"{subject_id}.csv"
        elif file_type == 'practice':
            filename = f"{subject_id}_practice.csv"
        else:
            raise ValueError(f"Unknown file_type for spaceship: {file_type}")
        filepath = self.data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        df = pd.read_csv(filepath)
        choices = df['choice1'].values.astype(int)
        states = df['final_state'].values.astype(int)
        rewards = df['reward'].values.astype(float)
        valid_idx = (choices >= 0) & (choices <= 1) & (states >= 0) & (states <= 1)
        return {
            'choices': choices[valid_idx],
            'states': states[valid_idx],
            'rewards': rewards[valid_idx],
            'n_trials': valid_idx.sum(),
            'subject_id': subject_id,
            'dataset': self.dataset,
            'file_type': file_type,
        }

    def load_all_subjects(self, file_type='game'):
        """Load all subjects for the split."""
        subject_ids = self.get_subject_ids(file_type)
        all_data = []
        for subject_id in subject_ids:
            try:
                all_data.append(self.load_subject_data(subject_id, file_type))
            except Exception as exc:
                print(f"Skip {subject_id}: {exc}")
        print(f"Loaded {len(all_data)} subjects from {self.dataset} ({file_type})")
        return all_data

    def get_transition_matrix(self):
        """Return the default 2x2 transition matrix."""
        return np.array([[0.7, 0.3], [0.3, 0.7]])


def load_dataset(dataset='magic_carpet', file_type='game', data_root='..'):
    """Convenience loader for a dataset split."""
    loader = TwoStepDataLoader(dataset, data_root)
    return loader.load_all_subjects(file_type)

