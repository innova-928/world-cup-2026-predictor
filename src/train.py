"""Fit and evaluate the aligned Bayesian classifier: python -m src.train."""
import json
import platform
import numpy as np
import pandas as pd
import scipy
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score
from .data import ROOT, FEATURES, LABELS, build, partner
from .bayesian import BayesianOutcomeModel, PARAMETERS

PROBABILITY_COLUMNS = ['p_team1_win', 'p_draw', 'p_team2_win']
PROTOCOL = {
    'model': 'Bayesian multinomial logistic regression', 'course_category': 'Bayesian Modeling',
    'target': 'Team 1 win / draw / Team 2 win, after extra time if played, before penalties',
    'timing': 'Rolling pre-match; earlier match outcomes update later features; no test-set weight refitting',
    'status': 'Retrospective exploratory comparison; these test outcomes were already inspected',
    'train': '1990-01-01 through 2021-12-31', 'validation': '2022-01-01 through 2026-06-10',
    'test': 'All 104 FIFA World Cup matches, 2026-06-11 through 2026-07-19',
    'final_refit': 'Train plus validation; 32351 original matches',
    'features': FEATURES, 'feature_engineering': 'Unmodified partner/wc_mlp.py, full history warm-up from 1872',
    'standardization': 'Fit on training rows plus neutral mirrored copies, matching the MLP',
    'likelihood': 'Categorical softmax, draw reference logit zero; each original match counted once',
    'priors': 'Independent Normal(0,1) slopes; Normal(0,1.5) intercepts; fixed, no search',
    'posterior': '44 parameters; Gaussian Laplace approximation; 4096 samples; seed 4420; not MCMC',
    'neutral_prediction': 'For each posterior sample, average original and reversed swapped-team probabilities',
    'primary_comparison_metric': 'RPS, matching partner; also report log loss, Brier, accuracy, Macro-F1 and draw recall',
    'intervals': '90% equal-tail approximate posterior intervals for conditional probabilities, not outcome coverage',
}


def evaluate(p, y):
    result = partner.score(p, y)
    pred = p.argmax(axis=1)
    result.update(macro_f1=float(f1_score(y, pred, labels=[0, 1, 2], average='macro', zero_division=0)),
                  draw_recall=float(recall_score(y, pred, labels=[1], average=None, zero_division=0)[0]),
                  top_label_ece=float(partner.ece(p, y)),
                  predicted_draws=int((pred == 1).sum()))
    return result


def main():
    reports, models = ROOT / 'reports', ROOT / 'models'
    reports.mkdir(exist_ok=True); models.mkdir(exist_ok=True)
    df, x, y, neutral, masks, stages, audit = build()
    rows, diagnostics = [], {}
    for split, fitmask in [('validation', masks['train']), ('test', masks['train'] | masks['validation'])]:
        mask = masks[split]
        print(f'Fitting {split}: {fitmask.sum()} matches; evaluating {mask.sum()}', flush=True)
        model = BayesianOutcomeModel().fit(x[fitmask], y[fitmask], neutral[fitmask])
        diagnostics[split] = model.diagnostics
        model.save(models / f'bayesian_{split}.npz')
        p, low, high = model.predict(x[mask], neutral[mask])
        rows.append({'model': PROTOCOL['model'], 'split': split, **evaluate(p, y[mask])})
        out = df.loc[mask, ['date', 'home_team', 'away_team', 'home_score', 'away_score', 'neutral']].copy()
        out['actual'] = [LABELS[k] for k in y[mask]]
        out['actual_code'] = y[mask]
        out['predicted'] = [LABELS[k] for k in p.argmax(axis=1)]
        if split == 'test':
            out['stage'] = stages
            for stage in ['group', 'knockout']:
                sm = stages == stage
                rows.append({'model': PROTOCOL['model'], 'split': f'test: {stage} stage', **evaluate(p[sm], y[mask][sm])})
            partner.plot_confusion(p, y[mask], str(reports / 'confusion_test.png'), 'Bayesian classifier, 2026 World Cup (n=104)')
            partner.plot_calibration(p, y[mask], str(reports / 'calibration_test.png'))
            coeff = pd.DataFrame({'parameter': PARAMETERS, 'map': model.mode,
                                  'posterior_mean': model.posterior.mean(axis=0),
                                  'q05': np.quantile(model.posterior, .05, axis=0),
                                  'q95': np.quantile(model.posterior, .95, axis=0)})
            coeff.to_csv(reports / 'posterior_coefficients.csv', index=False)
            diagnostics['test_confusion'] = confusion_matrix(y[mask], p.argmax(1), labels=[0, 1, 2]).tolist()
            diagnostics['test_classification'] = classification_report(y[mask], p.argmax(1), labels=[0, 1, 2],
                                                                       target_names=LABELS, output_dict=True, zero_division=0)
        for k, col in enumerate(PROBABILITY_COLUMNS):
            out[col], out[col+'_q05'], out[col+'_q95'] = p[:, k], low[:, k], high[:, k]
        out.to_csv(reports / f'predictions_{split}.csv', index=False)
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(reports / 'metrics.csv', index=False)
    for name, content in [('study_protocol', PROTOCOL), ('data_audit', audit), ('fit_diagnostics', diagnostics),
                          ('environment', {'python': platform.python_version(), 'numpy': np.__version__,
                                           'pandas': pd.__version__, 'scipy': scipy.__version__})]:
        (reports / f'{name}.json').write_text(json.dumps(content, indent=2), encoding='utf-8')
    results = pd.DataFrame(rows)
    lines = ['# Bayesian Model 1: aligned experiment', '',
             'Model 1 is a Bayesian multinomial logistic classifier with a Laplace posterior approximation.',
             'It is not a hierarchical Poisson score model and does not use MCMC.', '',
             '| Split | n | Accuracy | Log loss | Brier | RPS | Macro-F1 | Draw recall |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results.itertuples():
        lines.append(f'| {r.split} | {r.n} | {r.accuracy:.2%} | {r.log_loss:.4f} | {r.brier:.4f} | {r.rps:.4f} | {r.macro_f1:.4f} | {r.draw_recall:.2%} |')
    lines += ['', 'The test covers 72 group and 32 knockout matches. Scores include extra time but exclude penalty shootouts.',
              'Features update before each match using previous results; model weights remain fixed after the pre-tournament refit.',
              'These are retrospective rolling predictions, not forecasts made before the tournament.', '',
              'Accuracy does not measure probability quality. RPS, log loss and Brier are lower-is-better scores.',
              'Check the draw recall, calibration plot and the paired comparison before making claims of superiority.',
              'Probability intervals describe parameter uncertainty under the approximate posterior, not all sources of uncertainty.', '',
              'Training uses 27,753 matches; validation uses 4,598; final fitting uses 32,351 original observations.',
              'The scaler matches the MLP augmented training scaler, but mirrored copies are not independent Bayesian observations.',
              'No prior or model setting was selected by optimizing these test results. The test outcomes had already been viewed.',
              'Source duplicate identities and same-day source ordering are retained for parity; see data_audit.json and METHOD.md.']
    (reports / 'MODEL_REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(results.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
