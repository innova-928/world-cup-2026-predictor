"""Run the fixed Bayesian experiment: python -m src.train."""
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import confusion_matrix, classification_report

from .bayesian import BayesianOutcomeModel, PARAMETERS
from .data import ROOT, FEATURES, LABELS, HOSTS, build

PROTOCOL = {
    'model': 'Bayesian symmetric multinomial logistic regression',
    'course_category': 'Bayesian Modeling',
    'scope': 'World Cup group-stage result after 90 minutes plus stoppage time',
    'status': 'Retrospective exploratory analysis; earlier project test outcomes were already viewed',
    'training_ends': {'2018': 2014, '2022': 2018, '2026': 2022},
    'hyperparameter_selection': 'None: priors and feature settings are fixed before executing this version',
    'priors': {'win_coefficients': 'independent Normal(0, 1)', 'draw_intercept': 'Normal(0, 1.5)',
               'draw_absolute_elo_gap': 'Normal(0, 1)', 'normal_parameterization': 'mean, standard deviation'},
    'posterior': 'Gaussian Laplace approximation around the MAP; 4096 draws; seed 4420',
    'features': FEATURES,
    'feature_settings': {'history_start': '1960-01-01', 'elo_initial': 1500, 'elo_k': 24,
                         'non_neutral_home_bonus': 60, 'recent_window_matches': 10,
                         'minimum_recent_matches': 5, 'rest_days_cap': 60},
    'primary_metric': 'Log Loss',
    'secondary_metrics': ['Accuracy', 'Macro-F1', 'Draw Recall', 'Multiclass Brier Score'],
    'uncertainty': 'Equal-tail 90% intervals for conditional probabilities under the approximate posterior',
    'model_2': 'Not implemented; a future MLP may use the same data partitions and source features'
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def evaluate(y, probabilities):
    indices = np.array([LABELS.index(label) for label in y])
    predicted = np.array(LABELS)[probabilities.argmax(axis=1)]
    report = classification_report(y, predicted, labels=LABELS, output_dict=True, zero_division=0)
    return {'matches': len(y), 'accuracy': float(np.mean(np.asarray(y) == predicted)),
            'macro_f1': report['macro avg']['f1-score'], 'draw_recall': report['Draw']['recall'],
            'log_loss': float(-np.log(np.clip(probabilities[np.arange(len(y)), indices], 1e-15, 1)).mean()),
            'brier_score': float(np.mean(np.sum((probabilities - np.eye(3)[indices]) ** 2, axis=1))),
            'per_class': report, 'confusion_matrix': confusion_matrix(y, predicted, labels=LABELS).tolist()}


def predictive_check(model, frame):
    samples = model.samples(frame)
    uniform = np.random.default_rng(4421).random(samples.shape[:2])
    replicated = (uniform[..., None] > samples.cumsum(axis=2)).sum(axis=2)
    output = {}
    for index, label in enumerate(LABELS):
        counts = (replicated == index).sum(axis=1)
        low, high = np.quantile(counts, [.05, .95])
        output[label] = {'observed_count': int((frame.target == label).sum()),
                         'replicated_mean_count': float(counts.mean()),
                         'replicated_count_interval_90': [float(low), float(high)]}
    return output


def plot_evaluation(frame, mean, low, high, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    cm = confusion_matrix(frame.target, np.array(LABELS)[mean.argmax(axis=1)], labels=LABELS)
    axes[0].imshow(cm, cmap='Blues')
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, str(cm[i, j]), ha='center', va='center',
                         color='white' if cm[i, j] > cm.max() / 2 else 'black')
    axes[0].set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS,
                xlabel='Predicted class', ylabel='Observed class', title='Confusion matrix')
    axes[1].plot([0, 1], [0, 1], '--', color='gray')
    for c, label in enumerate(LABELS):
        groups = np.array_split(np.argsort(mean[:, c]), 4)
        axes[1].plot([mean[g, c].mean() for g in groups],
                     [(frame.target.to_numpy()[g] == label).mean() for g in groups], 'o-', label=label)
    axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel='Mean predicted probability',
                ylabel='Observed frequency', title='Calibration: four small descriptive bins')
    axes[1].legend()
    fig.suptitle(f'{int(frame.year.iloc[0])} World Cup group-stage replay')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_coefficients(table, path):
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    positions = np.arange(len(table))
    ax.errorbar(table['mean'], positions,
                xerr=[table['mean'] - table['lower_90'], table['upper_90'] - table['mean']],
                fmt='o', capsize=4, color='#176b87')
    ax.axvline(0, color='gray', linestyle='--')
    ax.set(yticks=positions, yticklabels=table.parameter, xlabel='Coefficient (RMS-scaled features)',
           title='Final model: approximate posterior means and 90% intervals')
    ax.invert_yaxis()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def report_text(results, coefficients):
    lines = ['# Model 1: Bayesian Modeling — executed results', '',
             'This independent rebuild uses Bayesian multinomial logistic regression. Model 2 is not implemented.', '',
             '**Scope:** men\'s World Cup group-stage results after 90 minutes plus stoppage time.',
             '**Study status:** retrospective exploratory analysis. Earlier project results for 2022 and 2026 were already viewed; these are not newly untouched tests or pre-event forecasts.', '',
             '| Replay | Training matches | Evaluation matches | Accuracy | Macro-F1 | Draw recall | Log loss | Reference log loss |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for year, result in results['evaluations'].items():
        m, ref = result['model'], result['class_frequency_reference']
        lines.append(f"| {year} | {result['training_matches']} | {m['matches']} | {m['accuracy']:.1%} | {m['macro_f1']:.3f} | {m['draw_recall']:.1%} | {m['log_loss']:.3f} | {ref['log_loss']:.3f} |")
    lines += ['', '## What the results show', '']
    for year, result in results['evaluations'].items():
        m, ref = result['model'], result['class_frequency_reference']
        direction = 'lower (better)' if m['log_loss'] < ref['log_loss'] else 'higher (worse)'
        lines.append(f"- {year}: model log loss is {direction} than the training-frequency reference; draw recall is {m['draw_recall']:.1%}.")
    lines += ['', 'The reference estimates the training draw rate and divides remaining mass equally between A and B. It is a non-ML benchmark, not a second course model.', '',
              '## What is Bayesian here?',
              '- Normal priors are specified for all seven coefficients. A categorical likelihood uses one observation per match.',
              '- The posterior mode and analytic Hessian define a Gaussian Laplace approximation. Predictions average 4,096 draws from that approximate posterior.',
              '- This is not MCMC. There are no MCMC chains, R-hat values, or effective sample sizes to report. Mode gradients and Hessian diagnostics are saved instead.',
              '- A 90% probability interval describes parameter uncertainty conditional on this model, prior, and data; it is not a guarantee about the match outcome.', '',
              '## Design and interpretation',
              '- Team A/B swapping exactly exchanges win probabilities and preserves draw probability for every posterior draw.',
              '- Five signed features enter the win logit. The draw logit has an intercept and an absolute Elo-gap term.',
              '- Features are scaled using training-only root-mean-square values, without centering. No duplicated or mirrored matches inflate the Bayesian likelihood.',
              '- Priors, feature settings, and posterior sample count were fixed before this version ran. 2018 is a development replay; no hyperparameter search was performed.',
              '- Each fit uses only earlier tournaments. Features stay frozen before the opening date of each tournament.', '',
              '## Limitations',
              '- Only a few hundred labeled World Cup matches are available; evaluation samples are small and matches are not fully independent.',
              '- The Gaussian posterior approximation may miss skew or tail behavior. The optimizer diagnostics do not prove approximation accuracy; MCMC cross-checking would be future work.',
              '- Intervals omit uncertainty in the constructed Elo/form features, source errors, and model specification.',
              '- Historical international scores can include extra time but exclude shootouts. They are only historical inputs; supervised labels come from group-stage regulation scores.',
              '- The preserved community datasets are not certified FIFA feeds. Post-event corrections may exist in the snapshot.',
              '- Historical successor-team names are aligned by a documented convention; this is an approximation.',
              '- No player lineups, injuries, betting odds, or knockout-advancement predictions are included.',
              '- A/B nominal labels and tournament-host status do not describe exact stadium home advantage.', '',
              '## Outputs',
              '- `metrics.json`: complete class metrics, posterior predictive checks, and numerical diagnostics.',
              '- `predictions_YEAR.csv`: probabilities and 90% intervals, without observed scores.',
              '- `scored_YEAR.csv`: predictions with observed outcomes for retrospective analysis.',
              '- `posterior_coefficients.csv` and `posterior_coefficients.png`: coefficient uncertainty.',
              '- `data_audit.json`: raw-file hashes, cleaning counts, and temporal boundaries.', '',
              '## Method references',
              '- [Stan reference: Laplace approximation](https://mc-stan.org/docs/reference-manual/laplace.html). The implementation here uses NumPy/SciPy, not Stan.',
              '- [SciPy minimize](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html).', '']
    return '\n'.join(lines)


def main():
    report = ROOT / 'reports'
    models = ROOT / 'models'
    processed = ROOT / 'data/processed'
    for folder in [report, models, processed]:
        folder.mkdir(parents=True, exist_ok=True)
    write_json(report / 'study_protocol.json', PROTOCOL)
    print('Verifying raw data and rebuilding tournament features...', flush=True)
    frame, states, audit = build()
    frame.to_csv(processed / 'matches.csv', index=False)
    write_json(report / 'data_audit.json', audit)
    results = {'protocol': PROTOCOL, 'probability_order': LABELS,
               'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                            'pandas': pd.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__},
               'evaluations': {}}
    for year, last_training_year in [(2018, 2014), (2022, 2018), (2026, 2022)]:
        training = frame[frame.year <= last_training_year].copy()
        evaluation = frame[frame.year == year].copy()
        assert training.year.max() < evaluation.year.min()
        model = BayesianOutcomeModel().fit(training)
        mean, low, high = model.predict(evaluation)
        output = evaluation[['year', 'date', 'cutoff', 'team_a', 'team_b', 'group']].copy()
        for c, label in enumerate(LABELS):
            output['p_' + label] = mean[:, c]
            output[label + '_lower_90'] = low[:, c]
            output[label + '_upper_90'] = high[:, c]
        output['prediction'] = np.array(LABELS)[mean.argmax(axis=1)]
        output.to_csv(report / f'predictions_{year}.csv', index=False)
        # Observed evaluation outcomes are accessed only after prediction export.
        draw_rate = float((training.target == 'Draw').mean())
        reference = np.tile([(1 - draw_rate) / 2, draw_rate, (1 - draw_rate) / 2], (len(evaluation), 1))
        prior_samples = model.samples(training, prior=True)
        prior_check = {'fraction_draws_matches_max_probability_above_0_95': float((prior_samples.max(axis=2) > .95).mean()),
                       'mean_class_probabilities': dict(zip(LABELS, map(float, prior_samples.mean(axis=(0, 1)))))}
        results['evaluations'][str(year)] = {'training_matches': len(training), 'training_end_year': last_training_year,
                                            'model': evaluate(evaluation.target, mean),
                                            'class_frequency_reference': evaluate(evaluation.target, reference),
                                            'numerical_diagnostics': model.diagnostics,
                                            'prior_predictive_check': prior_check,
                                            'posterior_predictive_check': predictive_check(model, evaluation)}
        output.assign(actual=evaluation.target.to_numpy(), score_a=evaluation.score_a.to_numpy(),
                      score_b=evaluation.score_b.to_numpy()).to_csv(report / f'scored_{year}.csv', index=False)
        plot_evaluation(evaluation, mean, low, high, report / f'evaluation_{year}.png')
        model.save(models / f'bayesian_{year}.npz')
        write_json(models / f'context_{year}.json', {'year': year, 'cutoff': str(evaluation.cutoff.iloc[0]),
                                                   'states': states[year], 'hosts': HOSTS[year],
                                                   'training_end_year': last_training_year})
        print(year, {key: value for key, value in results['evaluations'][str(year)]['model'].items()
                     if key in ['accuracy', 'macro_f1', 'draw_recall', 'log_loss']}, flush=True)
    coefficients = pd.DataFrame({'parameter': PARAMETERS, 'prior_sd': model.prior_sd, 'mode': model.mode,
                                 'mean': model.posterior_draws.mean(axis=0),
                                 'lower_90': np.quantile(model.posterior_draws, .05, axis=0),
                                 'upper_90': np.quantile(model.posterior_draws, .95, axis=0)})
    coefficients.to_csv(report / 'posterior_coefficients.csv', index=False)
    plot_coefficients(coefficients, report / 'posterior_coefficients.png')
    write_json(report / 'metrics.json', results)
    (report / 'MODEL_REPORT.md').write_text(report_text(results, coefficients), encoding='utf-8')
    print('Saved new Bayesian models, posterior summaries, predictions, and report.', flush=True)


if __name__ == '__main__':
    main()
