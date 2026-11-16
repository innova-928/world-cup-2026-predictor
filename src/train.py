"""Run: python -m src.train. All outputs are reproducible from locked data."""
import json
import platform
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, classification_report

from .features import ROOT, FEATURES, LABELS, HOSTS, build_dataset
from .model import fit_model, probabilities, empirical_prior


def metrics(y, p):
    prediction = np.array(LABELS)[p.argmax(axis=1)]
    return {'matches': len(y), 'accuracy': float(accuracy_score(y, prediction)),
            'macro_f1': float(f1_score(y, prediction, labels=LABELS, average='macro', zero_division=0)),
            'log_loss': float(log_loss(y, p, labels=LABELS)),
            'per_class': classification_report(y, prediction, labels=LABELS, output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(y, prediction, labels=LABELS).tolist()}


def export_predictions(frame, p, path):
    output = frame[['year', 'date', 'team_a', 'team_b', 'group', 'cutoff']].copy()
    for i, label in enumerate(LABELS):
        output['p_' + label] = p[:, i]
    output['prediction'] = np.array(LABELS)[p.argmax(axis=1)]
    output['model'] = 'LogisticRegression'
    output.to_csv(path, index=False, float_format='%.8f')
    return output


def plot_results(frame, p, folder, year):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    cm = confusion_matrix(frame.target, np.array(LABELS)[p.argmax(axis=1)], labels=LABELS)
    axes[0].imshow(cm, cmap='Blues')
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, str(cm[i,j]), ha='center', va='center', color='white' if cm[i,j] > cm.max()/2 else 'black')
    axes[0].set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS,
                xlabel='Predicted', ylabel='Observed', title=f'{year} group-stage confusion matrix')
    axes[1].plot([0,1], [0,1], '--', color='#999999', label='Ideal')
    for i, label in enumerate(LABELS):
        observed, estimated = calibration_curve((frame.target == label).astype(int), p[:,i], n_bins=4, strategy='quantile')
        axes[1].plot(estimated, observed, 'o-', label=label)
    axes[1].set(xlim=(0,1), ylim=(0,1), xlabel='Mean predicted probability', ylabel='Observed frequency',
                title='Calibration (small sample; descriptive only)')
    axes[1].legend(fontsize=8)
    fig.savefig(folder/f'evaluation_{year}.png', dpi=160)
    plt.close(fig)


def write_report(results, path):
    lines = ['# Model 1: Logistic Regression — executed results', '',
             'Target: 90-minute + stoppage-time outcome of a men\'s World Cup **group-stage** match.', '',
             'All team features are frozen strictly before each tournament opens. No in-tournament results update features.', '',
             '| Evaluation | Matches | Accuracy | Macro-F1 | Log loss | Prior log loss |',
             '|---|---:|---:|---:|---:|---:|']
    for key in ['validation_2018', 'test_2022', 'test_2026']:
        if key not in results:
            continue
        score = results[key]['model']
        prior = results[key]['class_frequency_reference']
        lines.append(f"| {key} | {score['matches']} | {score['accuracy']:.1%} | {score['macro_f1']:.3f} | {score['log_loss']:.3f} | {prior['log_loss']:.3f} |")
    lines += ['', f"Selected C: **{results['selected_C']}**, selected only by 2018 validation log loss.", '',
              'The 2022 log loss is worse than the class-frequency reference in this run. A good 2026 score alone is not evidence of stable performance.',
              'Inspect draw recall: in the delivered run no match in either holdout has Draw as its highest-probability class. Draw probabilities are still exported.', '',
              '## Protocol',
              '- Initial training: 1986–2014 group-stage matches.',
              '- Validation: 2018. C grid: 0.01, 0.1, 1, 10. No post-test tuning.',
              '- 2022 historical test: refit on 1986–2018, evaluate on 2022.',
              '- 2026 final replay: refit on 1986–2022; all history dates strictly earlier than 2026-06-11.',
              '- 2026 predictions are exported without result columns. Scoring is a separate subsequent step.',
              '- The frequency reference uses training labels only and is not a second fitted ML model.', '',
              '## Limitations',
              '- This is a retrospective replay made from the downloaded source revisions, not a prediction published before the tournament.',
              '- Sources are community-maintained, not certified FIFA feeds. Dates filter out future matches, but historical corrections may have been made later.',
              '- Only a few hundred World Cup group matches are available for supervised learning; holdout samples are small.',
              '- Historical form/Elo inputs use recorded international scores, including extra time where present, excluding penalty shootouts. Supervised labels use only World Cup group matches, where extra time does not apply.',
              '- Host feature indicates tournament co-host status, not stadium-specific travel advantage. Form does not adjust for opponent quality; Elo partly captures strength.',
              '- Elo begins at 1500 in 1960, K=20 for friendlies and 40 otherwise, home adjustment=100. These constants are fixed a priori, not tuned on holdouts.',
              '- No injuries, lineups, betting odds, player features, or advanced probability calibration.',
              '- Draws may rarely be the highest-probability class; inspect per-class recall and the confusion matrix.',
              '- No claim of betting profitability, causal feature effects, or generalization to knockout matches.', '',
              'See metrics.json for per-class results and data_audit.json for date boundaries.']
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    report = ROOT/'reports'
    models = ROOT/'models'
    processed = ROOT/'data'/'processed'
    for folder in [report, models, processed]:
        folder.mkdir(parents=True, exist_ok=True)
    dataset, audit, states = build_dataset(ROOT/'data'/'raw')
    dataset.to_csv(processed/'match_features.csv', index=False)
    train = dataset[dataset.year <= 2014]
    val = dataset[dataset.year == 2018]
    test = dataset[dataset.year == 2022]
    future = dataset[dataset.year == 2026]
    if dataset[dataset.year <= 2022].target.isna().any():
        raise ValueError('Historical World Cup labels are incomplete.')
    trials = []
    for c in [0.01, 0.1, 1.0, 10.0]:
        fitted = fit_model(train, c)
        trials.append({'C': c, 'validation_log_loss': log_loss(val.target, probabilities(fitted, val), labels=LABELS)})
    c = min(trials, key=lambda row: row['validation_log_loss'])['C']
    initial = fit_model(train, c)
    validation_probs = probabilities(initial, val)
    historical_train = dataset[dataset.year <= 2018]
    historical_model = fit_model(historical_train, c)
    test_probs = probabilities(historical_model, test)
    final_train = dataset[dataset.year <= 2022]
    final_model = fit_model(final_train, c)
    final_probs = probabilities(final_model, future)
    def comparison(training, frame, probs):
        return {'model': metrics(frame.target, probs), 'class_frequency_reference': metrics(frame.target, np.tile(empirical_prior(training), (len(frame),1)))}
    results = {'target': 'World Cup group-stage 90-minute result', 'selected_C': c, 'validation_trials': trials,
               'training_rows': {'initial': len(train), 'before_2022': len(historical_train), 'final': len(final_train)},
               'labels_in_probability_order': LABELS,
               'versions': {'python': platform.python_version(), 'sklearn': sklearn.__version__, 'pandas': pd.__version__, 'numpy': np.__version__},
               'validation_2018': comparison(train, val, validation_probs),
               'test_2022': comparison(historical_train, test, test_probs)}
    export_predictions(val, validation_probs, report/'validation_2018_predictions.csv')
    export_predictions(test, test_probs, report/'test_2022_predictions.csv')
    output = export_predictions(future, final_probs, report/'worldcup_2026_predictions.csv')
    if future.target.notna().all():
        # Only here do held-out 2026 targets enter a metric, after predictions are written.
        results['test_2026'] = comparison(final_train, future, final_probs)
        scored = output.assign(actual=future.target.to_numpy(), score_a=future.score_a.to_numpy(), score_b=future.score_b.to_numpy())
        scored.to_csv(report/'worldcup_2026_scored.csv', index=False, float_format='%.8f')
        plot_results(future, final_probs, report, 2026)
    plot_results(test, test_probs, report, 2022)
    coefficients = pd.DataFrame(final_model[-1].coef_.T, index=FEATURES, columns=final_model.classes_)
    coefficients.index.name = 'feature'
    coefficients.to_csv(report/'standardized_coefficients.csv')
    artifact = {'pipeline': final_model, 'features': FEATURES, 'labels': LABELS, 'states': states[2026],
                'hosts': HOSTS[2026], 'cutoff': future.cutoff.iloc[0], 'C': c, 'training_end_year': 2022,
                'source_revisions': json.loads((ROOT/'data'/'sources.lock.json').read_text())}
    joblib.dump(artifact, models/'logistic_regression.joblib')
    (report/'metrics.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
    (report/'data_audit.json').write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')
    write_report(results, report/'MODEL_REPORT.md')
    print(json.dumps({k:v for k,v in results.items() if k in ['selected_C','training_rows']}, indent=2))
    for name in ['validation_2018','test_2022','test_2026']:
        if name in results:
            print(name, {k:v for k,v in results[name]['model'].items() if k in ['matches','accuracy','macro_f1','log_loss']})
    print('Saved models/logistic_regression.joblib and reports/.')


if __name__ == '__main__':
    main()
