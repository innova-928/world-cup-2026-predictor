"""Only information strictly before each tournament's opening date is used."""
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['elo_diff', 'form_diff', 'goals_for_diff', 'goals_against_diff',
            'rest_days_diff', 'experience_diff', 'host_team_diff']
LABELS = ['A_win', 'B_win', 'Draw']
ALIASES = {
    'West Germany': 'Germany', 'Germany FR': 'Germany', 'FR Germany': 'Germany',
    'Soviet Union': 'Russia', 'USSR': 'Russia', 'Yugoslavia': 'Serbia',
    'Serbia and Montenegro': 'Serbia', 'USA': 'United States', 'United States of America': 'United States',
    'Korea Republic': 'South Korea', 'Korea DPR': 'North Korea',
    'IR Iran': 'Iran', 'Ivory Coast': "Ivory Coast", "Côte d'Ivoire": 'Ivory Coast',
    'Czechia': 'Czech Republic', 'Türkiye': 'Turkey', 'Curacao': 'Curaçao',
    'Congo DR': 'DR Congo', 'Cape Verde Islands': 'Cape Verde',
    'Ireland': 'Republic of Ireland', 'Bosnia-Herzegovina': 'Bosnia and Herzegovina',
    'Bosnia & Herzegovina': 'Bosnia and Herzegovina'
}
HOSTS = {1986: ['Mexico'], 1990: ['Italy'], 1994: ['United States'], 1998: ['France'],
         2002: ['South Korea', 'Japan'], 2006: ['Germany'], 2010: ['South Africa'],
         2014: ['Brazil'], 2018: ['Russia'], 2022: ['Qatar'],
         2026: ['Canada', 'Mexico', 'United States']}


def canonical(name):
    name = str(name).strip()
    return ALIASES.get(name, name)


def load_history(path):
    data = pd.read_csv(path)
    required = ['date', 'home_team', 'away_team', 'home_score', 'away_score', 'tournament', 'neutral']
    if not set(required).issubset(data):
        raise ValueError('International results schema is missing required columns.')
    data['date'] = pd.to_datetime(data['date'], errors='raise')
    for col in ['home_team', 'away_team']:
        if data[col].isna().any():
            raise ValueError('Missing team name.')
        data[col] = data[col].map(canonical)
    for col in ['home_score', 'away_score']:
        data[col] = pd.to_numeric(data[col], errors='raise')
    data = data.dropna(subset=['home_score', 'away_score']).copy()
    scores = data[['home_score', 'away_score']].to_numpy()
    if (scores < 0).any() or not np.equal(scores, np.floor(scores)).all():
        raise ValueError('Invalid score.')
    data['neutral'] = data['neutral'].astype(str).str.lower().map({'true': True, 'false': False})
    if data['neutral'].isna().any():
        raise ValueError('Unrecognized neutral-venue flag.')
    data = data.drop_duplicates()
    key = ['date', 'home_team', 'away_team', 'tournament']
    conflicting = data.duplicated(key, keep=False)
    excluded = int(conflicting.sum())
    # Do not arbitrarily choose a winner when the source supplies conflicting scores.
    data = data.loc[~conflicting].sort_values(key).reset_index(drop=True)
    data.attrs['ambiguous_history_rows_excluded'] = excluded
    return data


def load_worldcup(path, year):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    opening = min(m['date'] for m in data['matches'])
    rows = []
    for match in data['matches']:
        if not match.get('group'):
            continue  # Training and evaluation are explicitly group-stage only.
        score = match.get('score')
        score = score.get('ft') if isinstance(score, dict) else score
        known = isinstance(score, list) and len(score) == 2 and all(isinstance(v, int) and v >= 0 for v in score)
        rows.append({'year': year, 'date': match['date'], 'cutoff': opening,
                     'team_a': canonical(match['team1']), 'team_b': canonical(match['team2']),
                     'group': match['group'],
                     'score_a': score[0] if known else np.nan,
                     'score_b': score[1] if known else np.nan,
                     'target': ('A_win' if score[0] > score[1] else 'B_win' if score[0] < score[1] else 'Draw') if known else None})
    expected = 36 if year <= 1994 else 72 if year == 2026 else 48
    if len(rows) != expected:
        raise ValueError(f'{year}: expected {expected} group matches, found {len(rows)}.')
    result = pd.DataFrame(rows).sort_values(['date', 'team_a', 'team_b']).reset_index(drop=True)
    if result.duplicated(['date', 'team_a', 'team_b']).any():
        raise ValueError('Duplicate World Cup fixtures.')
    return result


def team_state(history, cutoff):
    cutoff = pd.Timestamp(cutoff)
    past = history[(history.date >= '1960-01-01') & (history.date < cutoff)]
    ratings = defaultdict(lambda: 1500.0)
    recent = defaultdict(lambda: deque(maxlen=5))
    counts = defaultdict(int)
    last = {}
    # Batch Elo updates by date: a match cannot affect another match on the same date.
    for day, matches in past.groupby('date', sort=True):
        delta = defaultdict(float)
        for m in matches.itertuples(index=False):
            a, b = m.home_team, m.away_team
            advantage = 0.0 if m.neutral else 100.0
            expected = 1 / (1 + 10 ** ((ratings[b] - ratings[a] - advantage) / 400))
            actual = 1.0 if m.home_score > m.away_score else 0.0 if m.home_score < m.away_score else 0.5
            k = 20.0 if m.tournament == 'Friendly' else 40.0
            change = k * (actual - expected)
            delta[a] += change
            delta[b] -= change
            for team, gf, ga in [(a, m.home_score, m.away_score), (b, m.away_score, m.home_score)]:
                points = 3 if gf > ga else 0 if gf < ga else 1
                recent[team].append((points, float(gf), float(ga)))
                counts[team] += 1
                last[team] = day
        for team, change in delta.items():
            ratings[team] += change
    state = {}
    for team in counts:
        arr = np.asarray(recent[team])
        state[team] = {'elo': ratings[team], 'form': float(arr[:, 0].mean()),
                       'goals_for': float(arr[:, 1].mean()), 'goals_against': float(arr[:, 2].mean()),
                       'rest_days': min((cutoff - last[team]).days, 90),
                       'experience': float(np.log1p(counts[team])),
                       'history_matches': counts[team], 'recent_matches': len(recent[team]),
                       'last_match_date': str(last[team].date())}
    return state, {'cutoff_exclusive': str(cutoff.date()), 'history_rows': len(past),
                   'history_max_date': str(past.date.max().date()) if len(past) else None}


def match_features(state, a, b, hosts):
    a, b = canonical(a), canonical(b)
    if a == b:
        raise ValueError('Teams must be different.')
    for team in [a, b]:
        if team not in state or state[team]['recent_matches'] < 5:
            raise ValueError(f'Insufficient historical coverage for {team!r}; check the team name.')
    result = {name + '_diff': state[a][name] - state[b][name]
              for name in ['elo', 'form', 'goals_for', 'goals_against', 'rest_days', 'experience']}
    result['host_team_diff'] = int(a in hosts) - int(b in hosts)
    return result


def build_dataset(raw):
    history = load_history(Path(raw) / 'results.csv')
    rows, audit, states = [], [], {}
    for year in range(1986, 2027, 4):
        fixtures = load_worldcup(Path(raw) / f'worldcup_{year}.json', year)
        state, info = team_state(history, fixtures.cutoff.iloc[0])
        states[year] = state
        audit.append({'year': year, **info, 'group_matches': len(fixtures),
                      'ambiguous_history_rows_excluded': history.attrs['ambiguous_history_rows_excluded']})
        for row in fixtures.to_dict('records'):
            rows.append({**row, **match_features(state, row['team_a'], row['team_b'], HOSTS[year])})
    return pd.DataFrame(rows), audit, states
