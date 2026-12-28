"""Exercise offline scan comparison using only local temporary reports and read-only fixtures."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.data.loader.financial_versions import source_row_digest
from src.ops import financial_pit_triage as review
from src.ops.financial_pit_types import Issue, Report

__all__ = []


def _issue(code: int, *rows: dict, kind: str = 'conflict', through: int = 20261225) -> Issue:
    fields = sorted({k for r in rows for k in r} - {'ts_code', 'secid', 'f_ann_date'})
    return {
        'table': 'income', 'secid': code, 'period': 20171231, 'from': 20210421, 'through': through,
        'kind': kind, 'blocking': True, 'modes': ['standard'], 'fields': fields,
        'candidates': [source_row_digest(r) for r in rows], 'rows': list(rows),
    }


def _mail(path: Path, issues: list[Issue], *, partial: bool = False, through: int = 20261225) -> Path:
    report: Report = {
        'identity': 'b' * 64, 'through': through, 'partitions': 2, 'checked': 1 if partial else 2,
        'errors': [{'table': 'income', 'period': 20181231, 'error': 'unavailable'}] if partial else [],
        'issues': issues, 'counts': {},
    }
    raw = json.dumps(report).encode()
    path.write_bytes(gzip.compress(raw) if path.suffix == '.gz' else raw)
    return path


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


class PITReviewTest(unittest.TestCase):
    def test_future_selection_needs_the_same_evidence_and_stays_blocked(self):
        issue = _issue(688565, dict(_vendor_day=20210421, ebit=1),
                       dict(_vendor_day=20210421, ebit=2), through=20210512)
        decision = dict(operation='select', status='confirmed', vendor_date=20210421,
                        selected=issue['candidates'][0], candidates='|'.join(issue['candidates']),
                        eligible_from=20210513)
        self.assertEqual(review._categories(issue, [decision]), ['核定生效前', '利润指标'])
        self.assertTrue(issue['blocking'])
        issue['candidates'].append('d' * 64)
        self.assertEqual(review._categories(issue, [decision]), ['利润指标'])
        issue.update(table='cashflow', fields=['free_cashflow'])
        self.assertEqual(review._categories(issue), ['供应商自由现金流'])

    def test_classifies_sign_only_separately_from_earnings_alias_and_zero(self):
        paired = _issue(688565, dict(assets_impair_loss=1), dict(assets_impair_loss=-1))
        self.assertEqual(review._categories(paired), ['减值正负号'])
        mixed = _issue(688565, dict(assets_impair_loss=1, ebit=3), dict(assets_impair_loss=-1, ebit=4))
        self.assertEqual(review._categories(mixed), ['利润指标'])
        alias = _issue(920469, dict(ts_code='832469.BJ', basic_eps=0), dict(ts_code='920469.BJ'))
        self.assertEqual(review._categories(alias), ['多代码', '零与空'])
        self.assertEqual(review._categories(_issue(688565, kind='missing')), ['missing'])
        unequal = _issue(688565, dict(assets_impair_loss=1), dict(assets_impair_loss=-2))
        self.assertEqual(review._categories(unequal), ['其他'])

    def test_local_match_is_only_evidence_and_partial_scan_never_closes_a_case(self):
        a = dict(ts_code='688565.SH', f_ann_date=20210421, assets_impair_loss=9793555.45)
        b = dict(a, assets_impair_loss=-9793555.45)
        frame = pd.DataFrame([dict(a, secid=688565), dict(b, secid=688566)])
        old = [_issue(688565, a, b), _issue(688566, a, b), _issue(688567, kind='missing')]
        changed = _issue(688566, b, dict(a, assets_impair_loss=1))
        current = [_issue(688565, b, a, through=20261228), changed, _issue(688568, kind='withdrawn')]
        with (
            TemporaryDirectory() as directory,
            patch.object(review.PATH, 'rslt_custom', Path(directory)),
            patch.object(review.DB, 'load', return_value=frame) as load
        ):
            previous = _mail(Path(directory) / 'old.json', old)
            path = _mail(Path(directory) / 'financial-pit-report.json.gz', current, through=20261228, partial=True)
            original = path.read_bytes()
            target = review.triage(path, previous=previous)
            load.assert_called_once_with('financial', 'income', 20171231, vendor_history=True, check_na_cols=False)
            self.assertEqual(path.read_bytes(), original)
            rows = _csv(target / 'cases.csv')
            self.assertEqual([row['增量'] for row in rows], ['延续', '变化', '新增'])
            self.assertEqual(json.loads(rows[0]['本机原行匹配摘要']), [source_row_digest(a)])
            self.assertEqual(json.loads(rows[0]['服务器差异值']), [b, a])
            self.assertEqual(sum(int(row['阻断']) for row in _csv(target / 'batches.csv')), 3)
            summary = json.loads((target / 'summary.json').read_bytes())
            self.assertEqual(summary['not_seen'], ['income/688567/20171231/20210421/missing'])
            self.assertEqual(summary['blocking'], 3)
            self.assertEqual(summary['errors'][0]['error'], 'unavailable')
            self.assertFalse(summary['local_errors'])

    def test_keeps_local_errors_and_does_not_use_untrusted_paths(self):
        with (
            TemporaryDirectory() as directory,
            patch.object(review.PATH, 'rslt_custom', Path(directory)),
            patch.object(review.DB, 'load', side_effect=OSError('local snapshot unavailable')) as load
        ):
            issue = _issue(688565, kind='evidence')
            path = _mail(Path(directory) / 'scan.json', [issue])
            output = review.triage(path)
            summary = json.loads((output / 'summary.json').read_bytes())
            self.assertIn('unavailable', summary['local_errors'][0])
            self.assertEqual(summary['blocking'], 1)
            issue['table'] = '../../outside'
            with self.assertRaises(ValueError):
                review.triage(_mail(path, [issue]))
            load.assert_called_once()

    def test_failed_review_matches_the_original_digest_across_a_code_change(self):
        row = dict(secid=874538, ts_code='874538.NQ', f_ann_date=20210421, ebit=207.00)
        digest = source_row_digest(row)
        item = _issue(920125, dict(candidates=digest + '|' + 'a' * 64, update_flag=99), kind='evidence')
        self.assertNotIn(digest, item['candidates'])
        with (
            TemporaryDirectory() as directory,
            patch.object(review.PATH, 'rslt_custom', Path(directory)),
            patch.object(review.DB, 'load', return_value=pd.DataFrame([row])),
        ):
            target = review.triage(_mail(Path(directory) / 'scan.json', [item]))
            case, = _csv(target / 'cases.csv')
            self.assertEqual(json.loads(case['本机原行匹配摘要']), [digest])
            self.assertEqual(case['阻断'], '1')
