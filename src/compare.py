"""Re-run the unchanged partner MLP, then compare identical held-out matches."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
from .data import ROOT, PARTNER_SHA256, verify_sources
from .train import PROBABILITY_COLUMNS, evaluate

PARTNER_ARTIFACTS = (
    'metrics.csv', 'predictions_wc2026.csv', 'run_summary.json',
    'fig_loss_curves.png', 'fig_calibration_val.png',
    'fig_confusion_test.png', 'fig_permutation_importance.png',
)


def run_partner(out):
    """Keep reproducible MLP results without its obsolete report templates."""
    env = os.environ.copy()
    env['OPENBLAS_NUM_THREADS'] = env['OMP_NUM_THREADS'] = '1'
    with tempfile.TemporaryDirectory(prefix='world-cup-mlp-') as directory:
        command = [sys.executable, str(ROOT / 'partner/wc_mlp.py'),
                   '--results', str(ROOT / 'data/raw/results.csv'),
                   '--worldcup', str(ROOT / 'data/raw/worldcup_2026.json'),
                   '--out', directory, '--seeds', '5']
        print('Running the full partner MLP grid and five seeds...', flush=True)
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f'Partner MLP failed (exit {result.returncode}):\n{result.stdout}\n{result.stderr}')
        artifacts = [Path(directory) / name for name in PARTNER_ARTIFACTS]
        for path in artifacts:
            if not path.is_file():
                raise FileNotFoundError(f'Missing partner result: {path.name}')
        out.mkdir(parents=True, exist_ok=True)
        for path in artifacts:
            shutil.copy2(path, out / path.name)


def paired_rps(a, b, y, repetitions=20000):
    target = np.cumsum(np.eye(3)[y], axis=1)[:, :2]
    def losses(p):
        return np.mean((np.cumsum(p, axis=1)[:, :2]-target)**2, axis=1)
    diff = losses(a)-losses(b)
    rng = np.random.default_rng(4420)
    boot = diff[rng.integers(0, len(y), size=(repetitions, len(y)))].mean(axis=1)
    return {'direction': 'Bayesian minus MLP ensemble; negative favors Bayesian',
            'mean_rps_difference': float(diff.mean()), 'iid_bootstrap_q025': float(np.quantile(boot, .025)),
            'iid_bootstrap_q975': float(np.quantile(boot, .975)), 'repetitions': repetitions, 'seed': 4420,
            'limitation': 'Descriptive paired match bootstrap assumes IID matches; shared teams and tournament dependence violate this. Not an equivalence test.'}


def main():
    sources = verify_sources()
    reports = ROOT / 'reports'
    if not (reports / 'predictions_test.csv').exists():
        raise SystemExit('Run python -m src.train first.')
    out = reports / 'partner_mlp'
    run_partner(out)
    bp = pd.read_csv(reports / 'predictions_test.csv')
    mp = pd.read_csv(out / 'predictions_wc2026.csv')
    keys = ['date', 'home_team', 'away_team', 'home_score', 'away_score', 'neutral', 'stage', 'actual']
    pd.testing.assert_frame_equal(bp[keys].reset_index(drop=True), mp[keys].reset_index(drop=True))
    b, m = bp[PROBABILITY_COLUMNS].to_numpy(), mp[PROBABILITY_COLUMNS].to_numpy()
    y = bp.actual_code.to_numpy(int)
    paired = paired_rps(b, m, y)
    bayes_metrics = pd.read_csv(reports / 'metrics.csv')
    partner_metrics = pd.read_csv(out / 'metrics.csv')
    for key, value in evaluate(m, y).items():
        partner_metrics.loc[(partner_metrics.model == 'MLP ensemble (5 seeds)') & (partner_metrics.split == 'test'), key] = value
    combined = pd.concat([partner_metrics, bayes_metrics], ignore_index=True)
    combined.to_csv(reports / 'comparison.csv', index=False)
    (reports / 'paired_comparison.json').write_text(json.dumps(paired, indent=2), encoding='utf-8')
    provenance = {'partner_sha256': PARTNER_SHA256, 'source_files': sources, 'seeds': 5, 'quick_mode': False,
                  'matched_test_predictions': len(bp), 'bayesian_test_predictions_sha256': hashlib.sha256((reports / 'predictions_test.csv').read_bytes()).hexdigest()}
    (reports / 'comparison_provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    lines = ['# Aligned comparison', '',
             'Same pinned sources, 21 features, chronological splits and 104 rolling pre-match test predictions.', '',
             '| Model | Test accuracy | Log loss | Brier | RPS |', '|---|---:|---:|---:|---:|']
    for r in combined[combined.split == 'test'].itertuples():
        lines.append(f'| {r.model} | {r.accuracy:.2%} | {r.log_loss:.4f} | {r.brier:.4f} | {r.rps:.4f} |')
    lines += ['', f"Bayesian minus MLP ensemble RPS: {paired['mean_rps_difference']:+.6f}; descriptive paired IID bootstrap 95% interval [{paired['iid_bootstrap_q025']:+.6f}, {paired['iid_bootstrap_q975']:+.6f}].",
              'Shared teams and tournament dependence limit this interval. A small point difference is not evidence of reliable superiority or equivalence.',
              'Both methods fail to select any draws by argmax in this test set; compare probabilities as well as accuracy.', '',
              'Model 1 is Bayesian multinomial logistic regression with a Laplace approximation, not a hierarchical Poisson model.',
              'The partner source is unchanged. Obsolete reference report templates are excluded; reports/table1.csv is the combined project table.',
              'The MLP selects epochs and architecture with unsymmetrized validation probabilities but evaluates symmetrized probabilities. This behavior is retained for reproduction.',
              'The Bayesian scaler uses the same augmented training rows; its likelihood counts each original observation once.',
              'No settings were tuned to beat these test scores; the analysis is retrospective and exploratory.']
    (reports / 'COMPARISON.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    table = combined[combined.split.isin(['validation', 'test'])].pivot(index='model', columns='split', values=['accuracy', 'log_loss', 'rps'])
    table.columns = [f'{split}_{metric}' for metric, split in table.columns]
    table.to_csv(reports / 'table1.csv')
    print(combined[combined.split == 'test'].to_string(index=False))
    print(json.dumps(paired, indent=2))


if __name__ == '__main__':
    main()
