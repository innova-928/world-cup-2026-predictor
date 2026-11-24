"""Checksum-pinned data and the partner's unchanged chronological feature pipeline."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from partner import wc_mlp as partner

ROOT = Path(__file__).resolve().parents[1]
FEATURES = list(partner.FEATURES)
LABELS = list(partner.CLASSES)
PARTNER_SHA256 = '2aadeaa4b26502d9d74014b5b1cf092d09d91bc23c62be002bc5237d83308af6'


def verify_sources(root=ROOT):
    records = json.loads((root / 'data/download_manifest.json').read_text(encoding='utf-8'))['files']
    for record in records:
        path = root / 'data/raw' / record['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'Source checksum mismatch: {path.name}')
    if hashlib.sha256((root / 'partner/wc_mlp.py').read_bytes()).hexdigest() != PARTNER_SHA256:
        raise ValueError('Partner source changed; review the alignment protocol before running.')
    return records


def align_world_cup(test, fixtures):
    if len(test) != 104 or len(fixtures) != 104:
        raise ValueError('Expected exactly 104 matches in both World Cup sources.')
    stages, used = [], set()
    for r in test.itertuples(index=False):
        cand = fixtures[(abs((fixtures.date-r.date).dt.days) <= 1) & (
            ((fixtures.team1 == r.home_team) & (fixtures.team2 == r.away_team)) |
            ((fixtures.team1 == r.away_team) & (fixtures.team2 == r.home_team)))]
        if len(cand) != 1 or cand.index[0] in used:
            raise ValueError(f'Missing, ambiguous or reused fixture: {r.home_team}-{r.away_team}')
        c = cand.iloc[0]
        scores = (c.score1, c.score2) if c.team1 == r.home_team else (c.score2, c.score1)
        if scores != (r.home_score, r.away_score):
            raise ValueError(f'Score mismatch: {r.home_team}-{r.away_team}')
        used.add(cand.index[0])
        stages.append(c.stage)
    if stages.count('group') != 72 or stages.count('knockout') != 32:
        raise ValueError('Unexpected stage counts.')
    return np.array(stages)


def build(root=ROOT):
    records = verify_sources(root)
    df = partner.load_results(root / 'data/raw/results.csv')
    x, y, _ = partner.build_features(df)
    neutral = df.neutral.to_numpy(bool)
    masks = {
        'train': ((df.date >= partner.TRAIN_START) & (df.date < partner.VAL_START)).to_numpy(),
        'validation': ((df.date >= partner.VAL_START) & (df.date < partner.TEST_START)).to_numpy(),
        'test': ((df.tournament == 'FIFA World Cup') & (df.date >= partner.TEST_START) &
                 (df.date <= partner.TEST_END)).to_numpy(),
    }
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError('Nonfinite features.')
    if np.any(sum(masks.values()) > 1):
        raise ValueError('Overlapping splits.')
    fixtures = partner.load_openfootball(str(root / 'data/raw/worldcup_2026.json'))
    stages = align_world_cup(df[masks['test']], fixtures)
    identity = ['date', 'home_team', 'away_team', 'tournament']
    active = df[df.date >= partner.TRAIN_START]
    appearances = pd.concat([active[['date', 'home_team']].rename(columns={'home_team': 'team'}),
                             active[['date', 'away_team']].rename(columns={'away_team': 'team'})])
    audit = {
        'source_files': records, 'partner_sha256': PARTNER_SHA256,
        'scored_rows': len(df), 'split_counts': {k: int(v.sum()) for k, v in masks.items()},
        'final_training_matches': int((masks['train'] | masks['validation']).sum()),
        'world_cup_crosscheck': {'matched': 104, 'score_mismatches': 0, 'group': 72, 'knockout': 32},
        'duplicate_identity_rows_retained': int(df.duplicated(identity, keep=False).sum()),
        'same_team_date_groups_since_1990': int((appearances.groupby(['date', 'team']).size() > 1).sum()),
        'timing': 'Rolling pre-match features; previous test outcomes update later features; fitted weights stay fixed.',
        'same_day_policy': 'Stable source order, exactly as in partner code; no kickoff-time information.',
    }
    return df, x, y, neutral, masks, stages, audit


def hypothetical_features(team_a, team_b, date, neutral=True, root=ROOT):
    date = pd.Timestamp(date)
    if date < partner.TEST_START:
        raise ValueError('The final model is trained through 2026-06-10; choose a later date.')
    df = partner.load_results(root / 'data/raw/results.csv')
    a, b = partner.team_name(team_a), partner.team_name(team_b)
    history = df[df.date < date].copy()
    known = set(history.home_team) | set(history.away_team)
    if a == b or a not in known or b not in known:
        raise ValueError('Choose two distinct teams with historical records.')
    query = pd.DataFrame([dict(date=date, home_team=a, away_team=b, home_score=0,
                              away_score=0, tournament='FIFA World Cup', neutral=neutral)])
    x, _, _ = partner.build_features(pd.concat([history, query], ignore_index=True))
    return x.tail(1), {'team1': a, 'team2': b, 'date': str(date.date()), 'neutral': neutral,
                       'history_latest': str(history.date.max().date()),
                       'note': 'Hypothetical matchup using the pinned snapshot; excludes all same-day games.'}
