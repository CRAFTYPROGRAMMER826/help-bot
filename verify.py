"""Structural verification of the submission. Does not measure factual accuracy."""
import csv
from pathlib import Path
from ingestion import load_articles, get_active_articles, QUESTIONS_PATH

path = Path(__file__).resolve().parent / 'answers.csv'
with QUESTIONS_PATH.open(encoding='utf-8') as f:
    expected = [r['id'] for r in csv.DictReader(f)]
with path.open(encoding='utf-8', newline='') as f:
    reader = csv.DictReader(f)
    assert reader.fieldnames == ['id', 'answer', 'article_ids'], reader.fieldnames
    rows = list(reader)
assert len(rows) == len(expected), f'{len(rows)} of {len(expected)} rows'
assert len({r['id'] for r in rows}) == len(rows), 'Duplicate question IDs'
assert set(r['id'] for r in rows) == set(expected), 'Missing or unexpected IDs'
active_ids = {a['id'] for a in get_active_articles(load_articles())}
errors = []
for row in rows:
    if not row['answer'].strip():
        errors.append((row['id'], 'Empty answer'))
    cited = {s.strip() for s in row['article_ids'].split(';') if s.strip()}
    if not cited <= active_ids:
        errors.append((row['id'], f'Invalid or superseded citations: {cited-active_ids}'))
    if 'processing error' in row['answer'].lower():
        errors.append((row['id'], 'Generation failed'))
for error in errors:
    print(*error)
assert not errors, f'{len(errors)} issues found'
print(f'PASS: {len(rows)} rows, correct columns and IDs, active citations only, no detected processing-error placeholders.')
print('This is a structural check, not factual accuracy. Review answers against source articles separately.')
