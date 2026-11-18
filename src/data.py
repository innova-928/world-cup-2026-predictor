"""Validate the preserved source snapshot and build pre-tournament features."""
import hashlib
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['elo_difference', 'recent_points_difference', 'recent_goal_balance_difference',
            'rest_days_difference', 'host_difference']
LABELS = ['A_win', 'Draw', 'B_win']
HOSTS = {1986: ['Mexico'], 1990: ['Italy'], 1994: ['United States'], 1998: ['France'],
         2002: ['Japan', 'South Korea'], 2006: ['Germany'], 2010: ['South Africa'],
         2014: ['Brazil'], 2018: ['Russia'], 2022: ['Qatar'],
         2026: ['Canada', 'Mexico', 'United States']}
ALIASES = {'West Germany': 'Germany', 'Germany FR': 'Germany', 'FR Germany': 'Germany',
           'Soviet Union': 'Russia', 'USSR': 'Russia', 'Yugoslavia': 'Serbia',
           'Serbia and Montenegro': 'Serbia', 'USA': 'United States',
           'United States of America': 'United States', 'Korea Republic': 'South Korea',
           'Korea DPR': 'North Korea', 'IR Iran': 'Iran', "Côte d'Ivoire": 'Ivory Coast',
           'Czechia': 'Czech Republic', 'Türkiye': 'Turkey', 'Curacao': 'Curaçao',
           'Congo DR': 'DR Congo', 'Cape Verde Islands': 'Cape Verde',
           'Ireland': 'Republic of Ireland', 'Bosnia-Herzegovina': 'Bosnia and Herzegovina',
           'Bosnia & Herzegovina': 'Bosnia and Herzegovina'}


def team_name(value):
    name = str(value).strip()
    return ALIASES.get(name, name)


def verify_sources(root=ROOT):
    manifest = json.loads((root / 'data/download_manifest.json').read_text(encoding='utf-8'))
    checked = []
    for record in manifest['files']:
        path = root / 'data/raw' / record['file']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record['sha256']:
            raise ValueError(f'Source checksum mismatch: {path.name}')
        checked.append({'file': path.name, 'sha256': digest})
    return checked


def read_history(path):
    frame = pd.read_csv(path)
    required = ['date', 'home_team', 'away_team', 'home_score', 'away_score', 'neutral', 'tournament']
    if not set(required).issubset(frame.columns):
        raise ValueError('Historical data schema is incomplete.')
    if frame[['date', 'home_team', 'away_team']].isna().any().any():
        raise ValueError('Missing historical match identity.')
    frame['date'] = pd.to_datetime(frame.date, errors='raise')
    for column in ['home_team', 'away_team']:
        frame[column] = frame[column].map(team_name)
    frame['neutral'] = frame.neutral.astype(str).str.lower().map({'true': True, 'false': False})
    if frame.neutral.isna().any():
        raise ValueError('Invalid neutral-venue indicator.')
    for column in ['home_score', 'away_score']:
        frame[column] = pd.to_numeric(frame[column], errors='raise')
    missing_scores = int(frame[['home_score', 'away_score']].isna().any(axis=1).sum())
    frame = frame.dropna(subset=['home_score', 'away_score']).copy()
    scores = frame[['home_score', 'away_score']].to_numpy()
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores != np.floor(scores)).any():
        raise ValueError('Invalid historical goals.')
    key = ['date', 'home_team', 'away_team', 'tournament']
    frame = frame.drop_duplicates(key + ['home_score', 'away_score', 'neutral'])
    ambiguous = frame.duplicated(key, keep=False)
    excluded = int(ambiguous.sum())
    frame = frame.loc[~ambiguous].sort_values(key).reset_index(drop=True)
    if (frame.home_team == frame.away_team).any():
        raise ValueError('A historical match has identical teams.')
    return frame, {'ambiguous_rows_excluded': excluded, 'missing_score_rows_excluded': missing_scores}


def read_world_cup(path, year):
    matches = json.loads(Path(path).read_text(encoding='utf-8'))['matches']
    cutoff = min(match['date'] for match in matches)
    records = []
    for match in matches:
        if not match.get('group'):
            continue
        score = match.get('score')
        if isinstance(score, dict):
            score = score.get('ft')
        known = (isinstance(score, list) and len(score) == 2
                 and all(type(value) is int and value >= 0 for value in score))
        target = None if not known else LABELS[0 if score[0] > score[1] else 2 if score[0] < score[1] else 1]
        records.append({'year': year, 'date': match['date'], 'cutoff': cutoff,
                        'team_a': team_name(match['team1']), 'team_b': team_name(match['team2']),
                        'group': match['group'], 'score_a': score[0] if known else None,
                        'score_b': score[1] if known else None, 'target': target})
    result = pd.DataFrame(records).sort_values(['date', 'team_a', 'team_b']).reset_index(drop=True)
    expected = 36 if year < 1998 else 72 if year == 2026 else 48
    if len(result) != expected or result.duplicated(['date', 'team_a', 'team_b']).any():
        raise ValueError(f'Unexpected or duplicated group-stage fixtures in {year}.')
    return result


def snapshot(history, cutoff):
    """Freeze all team information before the first match of a tournament."""
    boundary = pd.Timestamp(cutoff)
    past = history[(history.date >= '1960-01-01') & (history.date < boundary)]
    rating = defaultdict(lambda: 1500.0)
    recent = defaultdict(lambda: deque(maxlen=10))
    last = {}
    for date, day in past.groupby('date', sort=True):
        changes = defaultdict(float)
        # Same-day matches use ratings from the start of that date.
        for match in day.itertuples(index=False):
            a, b = match.home_team, match.away_team
            home_bonus = 0 if match.neutral else 60
            expected = 1 / (1 + 10 ** ((rating[b] - rating[a] - home_bonus) / 400))
            outcome = 1 if match.home_score > match.away_score else 0 if match.home_score < match.away_score else .5
            adjustment = 24 * (outcome - expected)
            changes[a] += adjustment
            changes[b] -= adjustment
            for team, goals, conceded in [(a, match.home_score, match.away_score), (b, match.away_score, match.home_score)]:
                points = 3 if goals > conceded else 1 if goals == conceded else 0
                recent[team].append((points, float(goals - conceded)))
                last[team] = date
        for team, adjustment in changes.items():
            rating[team] += adjustment
    states = {team: {'elo': rating[team], 'recent_points': float(np.mean(values, axis=0)[0]),
                     'recent_goal_balance': float(np.mean(values, axis=0)[1]),
                     'rest_days': min(60, (boundary - last[team]).days),
                     'recent_matches': len(values), 'last_match_date': str(last[team].date())}
              for team, values in recent.items()}
    audit = {'cutoff_exclusive': str(boundary.date()), 'history_rows': len(past),
             'latest_history_date': str(past.date.max().date()) if len(past) else None}
    return states, audit


def matchup(states, team_a, team_b, hosts):
    a, b = team_name(team_a), team_name(team_b)
    if a == b:
        raise ValueError('Choose two different teams.')
    for team in [a, b]:
        if team not in states or states[team]['recent_matches'] < 5:
            raise ValueError(f'Insufficient historical data for {team!r}.')
    values = [states[a][key] - states[b][key]
              for key in ['elo', 'recent_points', 'recent_goal_balance', 'rest_days']]
    values.append(int(a in hosts) - int(b in hosts))
    return dict(zip(FEATURES, values))


def build(root=ROOT):
    checksums = verify_sources(root)
    history, cleaning = read_history(root / 'data/raw/results.csv')
    rows, snapshots, audits = [], {}, []
    for year in HOSTS:
        fixtures = read_world_cup(root / f'data/raw/worldcup_{year}.json', year)
        states, audit = snapshot(history, fixtures.cutoff.iloc[0])
        snapshots[year] = states
        audits.append({'year': year, 'matches': len(fixtures), **audit})
        for record in fixtures.to_dict('records'):
            rows.append({**record, **matchup(states, record['team_a'], record['team_b'], HOSTS[year])})
    frame = pd.DataFrame(rows)
    if frame.target.isna().any():
        raise ValueError('This retrospective experiment requires complete group-stage labels.')
    return frame, snapshots, {'sources_verified': checksums, 'cleaning': cleaning, 'tournaments': audits}
