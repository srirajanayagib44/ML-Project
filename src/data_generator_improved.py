"""
Improved synthetic ransomware dataset generator with more realistic/noisy distributions
and overlapping classes. Generates per-sample aggregated telemetry with correlations and
occasional outliers to mimic real-world noise.

Usage:
python src/data_generator_improved.py --output data/synthetic_ransomware_improved.csv --n 5000
"""
import argparse
import numpy as np
import pandas as pd


def generate_improved(n_samples=5000, ransomware_frac=0.2, random_state=42, noise_level=0.1):
    rng = np.random.RandomState(random_state)
    n_ransom = int(n_samples * ransomware_frac)
    n_normal = n_samples - n_ransom

    rows = []

    # Helper to create a sample given a base behavior
    def make_sample(is_ransom):
        if not is_ransom:
            # Baseline normal behaviors
            file_renames = rng.poisson(lam=0.5)
            encrypted = rng.poisson(lam=0.05)
            entropy = rng.normal(loc=4.5, scale=0.35)
            rw = rng.normal(loc=50, scale=12)
            proc_rate = rng.normal(loc=5, scale=2.5)
            cpu_spikes = rng.poisson(lam=0.2)
        else:
            # Ransomware behavior with variability and overlap
            # sometimes stealthy variants have lower renames but higher entropy
            stealth = rng.rand() < 0.2
            if stealth:
                file_renames = rng.poisson(lam=3)
                encrypted = rng.poisson(lam=8)
                entropy = rng.normal(loc=6.0, scale=0.7)
                rw = rng.normal(loc=180, scale=80)
                proc_rate = rng.normal(loc=12, scale=8)
                cpu_spikes = rng.poisson(lam=3)
            else:
                file_renames = rng.poisson(lam=12)
                encrypted = rng.poisson(lam=40)
                entropy = rng.normal(loc=6.8, scale=0.9)
                rw = rng.normal(loc=350, scale=120)
                proc_rate = rng.normal(loc=22, scale=12)
                cpu_spikes = rng.poisson(lam=6)

        # Introduce feature correlations and noise
        # encrypted files tends to grow with read/write freq and renames
        encrypted = int(max(0, encrypted + 0.01 * rw + 0.5 * file_renames + rng.normal(scale=2)))

        # entropy can spike with encryption and also with random file changes
        entropy = float(max(0.1, entropy + 0.02 * (encrypted) + rng.normal(scale=noise_level)))

        # read/write frequency noise and occasional bursts
        if rng.rand() < 0.02:
            rw *= rng.uniform(1.5, 3.0)
        rw = float(max(0, rw + rng.normal(scale=5)))

        # process execution rate noisy
        proc_rate = float(max(0, proc_rate + rng.normal(scale=1.5)))

        # occasional outliers in normal class
        if not is_ransom and rng.rand() < 0.01:
            file_renames += rng.randint(3, 10)
            rw *= rng.uniform(1.5, 2.5)
            encrypted += rng.randint(1, 5)

        # clip sensible ranges
        entropy = min(max(entropy, 0), 8)
        return {
            'file_renames_per_min': float(file_renames),
            'encrypted_files': float(encrypted),
            'avg_file_entropy': entropy,
            'read_write_freq': rw,
            'process_exec_rate': proc_rate,
            'cpu_spike_events': float(cpu_spikes),
        }

    # Build dataset with mixing to create overlap
    for _ in range(n_normal):
        rows.append({**make_sample(False), 'label': 'Normal'})
    for _ in range(n_ransom):
        rows.append({**make_sample(True), 'label': 'Ransomware'})

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Add small global noise across dataset
    for col in ['file_renames_per_min', 'encrypted_files', 'avg_file_entropy', 'read_write_freq', 'process_exec_rate', 'cpu_spike_events']:
        df[col] = df[col] + rng.normal(scale=noise_level * df[col].max() * 0.02, size=len(df))

    # Final clipping
    df['avg_file_entropy'] = df['avg_file_entropy'].clip(0, 8)
    df['read_write_freq'] = df['read_write_freq'].clip(0)
    df['process_exec_rate'] = df['process_exec_rate'].clip(0)

    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default='data/synthetic_ransomware_improved.csv')
    parser.add_argument('--n', type=int, default=5000)
    parser.add_argument('--frac', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--noise', type=float, default=0.12)
    args = parser.parse_args()

    df = generate_improved(n_samples=args.n, ransomware_frac=args.frac, random_state=args.seed, noise_level=args.noise)
    df.to_csv(args.output, index=False)
    print(f"Saved improved synthetic dataset to {args.output} (n={len(df)})")
