"""
Synthetic dataset generator for ransomware behavioral telemetry.
Generates labeled rows with features:
- file_renames_per_min
- encrypted_files
- avg_file_entropy
- read_write_freq
- process_exec_rate
- cpu_spike_events
- label (Normal or Ransomware)

Usage:
python src/data_generator.py --output data/synthetic_ransomware.csv --n 5000
"""
import argparse
import numpy as np
import pandas as pd


def generate_synthetic(n_samples=5000, ransomware_frac=0.2, random_state=42):
    rng = np.random.RandomState(random_state)
    n_ransom = int(n_samples * ransomware_frac)
    n_normal = n_samples - n_ransom

    # Normal behavior distributions
    normal = {
        'file_renames_per_min': rng.poisson(lam=0.5, size=n_normal).astype(float),
        'encrypted_files': rng.poisson(lam=0.1, size=n_normal).astype(float),
        'avg_file_entropy': rng.normal(loc=4.5, scale=0.3, size=n_normal),
        'read_write_freq': rng.normal(loc=50, scale=10, size=n_normal),
        'process_exec_rate': rng.normal(loc=5, scale=2, size=n_normal),
        'cpu_spike_events': rng.poisson(lam=0.2, size=n_normal).astype(float),
    }

    # Ransomware-like behavior distributions (higher renames, encryption, entropy changes, writes)
    ransom = {
        'file_renames_per_min': rng.poisson(lam=10, size=n_ransom).astype(float),
        'encrypted_files': rng.poisson(lam=30, size=n_ransom).astype(float),
        'avg_file_entropy': rng.normal(loc=6.5, scale=0.8, size=n_ransom),
        'read_write_freq': rng.normal(loc=300, scale=80, size=n_ransom),
        'process_exec_rate': rng.normal(loc=20, scale=10, size=n_ransom),
        'cpu_spike_events': rng.poisson(lam=5, size=n_ransom).astype(float),
    }

    df_normal = pd.DataFrame(normal)
    df_normal['label'] = 'Normal'

    df_ransom = pd.DataFrame(ransom)
    df_ransom['label'] = 'Ransomware'

    df = pd.concat([df_normal, df_ransom], ignore_index=True).sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Clip some values to be realistic
    df['avg_file_entropy'] = df['avg_file_entropy'].clip(0, 8)
    df['read_write_freq'] = df['read_write_freq'].clip(0)
    df['process_exec_rate'] = df['process_exec_rate'].clip(0)

    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default='data/synthetic_ransomware.csv')
    parser.add_argument('--n', type=int, default=5000)
    parser.add_argument('--frac', type=float, default=0.2, help='Fraction of ransomware samples')
    args = parser.parse_args()

    df = generate_synthetic(n_samples=args.n, ransomware_frac=args.frac)
    df.to_csv(args.output, index=False)
    print(f"Saved synthetic dataset to {args.output} (n={len(df)})")
