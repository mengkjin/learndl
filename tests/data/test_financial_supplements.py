"""Regression coverage for reviewed point-in-time financial filings."""
from __future__ import annotations

import csv
from datetime import date, timedelta
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd
import numpy as np

from src.data.loader import DATAVENDOR, financial_data
from src.data.loader.financial_data import FDataAccess
from src.data.loader.financial_supplements import FinancialSupplements
from src.proj import DB, PATH

__all__ = ['FinancialSupplementsTest']

_ROOT = PATH.resource / 'default_data' / 'supplement' / 'financial'


def _supplement_row(table: str, secid: int, period: int, announced: int) -> dict[str, str | int | float | bool | None]:
    filings = PATH.read_json(_ROOT / table / f'{secid}.json')['filings']
    scope = {'secid': secid, 'end_date': period, 'ann_date': announced}
    return next(record['row'] for record in filings if record['scope'] == scope)


class FinancialSupplementsTest(unittest.TestCase):
    def test_capital_versions_change_roic_inputs_only_from_publication(self):
        for code, boundaries in (
            (920489, [(20220420, None), (20220421, 640550654.50), (20260130, 640550654.50),
                      (20260131, 639806466.37)]),
            (920249, [(20220427, None), (20220428, 808432405.41), (20230130, 808432405.41)]),
        ):
            # Include an unrelated security and a still later original vendor value.
            raw = pd.DataFrame(dict(secid=[code, code + 1], ann_date=[20260201, 20220120],
                                    end_date=20211231, update_flag=1, invest_capital=[100., 9.]))
            with patch.object(financial_data.INDI, 'gets', return_value=raw.set_index('end_date')):
                for day, expected in [*boundaries, (20260201, 100.)]:
                    with self.subTest(code=code, day=day):
                        cases = pd.DataFrame(dict(secid=[code, code + 1]))
                        result = financial_data._with_opening_capital(cases, day, 20220930)
                        value = result.opening_capital.iloc[0]
                        if expected is None:
                            self.assertTrue(pd.isna(value))
                        else:
                            self.assertAlmostEqual(value, expected)
                        self.assertEqual(result.opening_capital.iloc[1], 9.)

    def test_300600_early_indicators_stop_at_the_later_vendor_version(self):
        versions = (
            (20240930, 20241024, 20241025, (-22983531.55, -725791.78, 47881995.16, -.0427)),
            (20241231, 20250425, 20250426, (-31560405.49, -6510391.39, 80439667.61, .0022)),
            (20250331, 20250425, 20250426, (-6248649.11, 1688749.67, 13838375.7, -.0846)),
            (20250630, 20250825, 20250826, (-28205022.89, 3271995.96, 13534761.49, -.0569)),
            (20250930, 20251022, 20251023, (-43215219.69, 5233092.63, 22697960.10, -.0797)),
            (20251231, 20260403, 20260404, (-69712196.07, 14689839.44, 40416680.24, .1122)),
            (20260331, 20260423, 20260424, (-5438253.13, 1242891.71, 15289410.24, -.1471)),
        )
        for period, published, first, values in versions:
            for field, original in zip(('profit_dedt', 'extra_item', 'gross_margin', 'ocfps'), values, strict=True):
                with self.subTest(period=period, field=field):
                    raw = pd.DataFrame({'secid': [300600, 300601], 'ann_date': [20261030, first],
                                        'update_flag': ['1', '1'], field: [17., 23.]},
                                       index=pd.Index([period, period], name='end_date'))
                    with patch.object(financial_data.INDI, 'gets', return_value=raw):
                        rows = financial_data._prepare_filings(financial_data.INDI, (period,), 'indicator', field)
                    for day, value in ((published, None), (first, original), (20261029, original), (20261030, 17.)):
                        selected = financial_data._select_pit_rows(rows, field, day, 'indicator')[field]
                        self.assertEqual(selected.get((300600, period)), value)
                        self.assertEqual(selected.get((300601, period)), 23. if day >= first else None)

    def test_december_23_restatements_and_issuer_transition(self):
        # Issuer, period, field, original effective date/value, restatement date/value.
        versions = (
            (920152, 20241231, 'eps', 20250429, -.3063, 20260429, -.3159),
            (920152, 20250630, 'eps', 20250829, -.4026, 20260429, -.3432),
            (920152, 20250331, 'profit_dedt', 20250429, -26454495.65, 20260429, -23555851.45),
            (874519, 20221231, 'gross_margin', 20240731, 202489697.67, 20250429, 196379596.19),
            (874519, 20231231, 'gross_margin', 20240731, 252470654.78, 20250429, 243450122.54),
            (920249, 20221231, 'profit_dedt', 20230427, 91500012.09, 20260131, 87573494.84),
            (920249, 20231231, 'profit_dedt', 20240427, -18317077.86, 20260131, -26910536.78),
            (920489, 20211231, 'profit_dedt', 20220421, 50620089.03, 20260131, 46807902.59),
            (920489, 20221231, 'profit_dedt', 20230428, 40023952.29, 20260131, 29039198.40),
        )
        access = financial_data.INDI
        filings = access.supplements
        assert filings is not None
        for code, period, field, first, original, changed, revised in versions:
            with self.subTest(code=code, period=period, field=field):
                new = 920156 if code == 874519 else code
                source = [(code, first, original), (new, 20261224, 19.)]
                if code == 874519:
                    source.extend([(code, 20250625, original), (new, 20250625, revised)])
                elif code == 920152:
                    source.append((code, first, revised))
                raw = pd.DataFrame(source, columns=['secid', 'ann_date', field]).assign(
                    end_date=period, update_flag='1').set_index('end_date')
                with patch.object(access, 'gets', return_value=raw):
                    rows = financial_data._prepare_filings(access, (period,), 'indicator', field)
                dates = [first, changed]
                if code == 874519:
                    dates.extend([20250625, 20260427])
                checks = [int((date.fromisoformat(str(day)) + timedelta(days=offset)).strftime('%Y%m%d'))
                          for day in dates for offset in (-1, 0, 1)]
                for day in [*checks, 20261223, 20261224]:
                    visible = filings.alias(rows, day)
                    selected = financial_data._select_pit_rows(visible, field, day, 'indicator')[field]
                    expected = None if day < first else original if day < changed else revised
                    self.assertEqual(selected.get((new if day >= 20260427 else code, period)),
                                     19. if day == 20261224 else expected)

    def test_disclosure_boundaries_and_later_vendor_updates(self):
        versions = {
            'assets_to_eqt': (2.1733, 2.203, 2.2682, 2.5115, 2.5572, 2.7593),
            'ca_to_assets': (66.0553, 65.4636, 64.305, 70.4055, 69.8462, 68.1637),
            'current_ratio': (1.791, 1.7548, 1.6909, 1.6639, 1.6314, 1.5252),
            'debt_to_assets': (53.9875, 54.6067, 55.9121, 60.1826, 60.8951, 63.7583),
            'debt_to_eqt': (1.1733, 1.203, 1.2682, 1.5115, 1.5572, 1.7593),
            'eps': (.65, .61, .19, .2440, .2245, .0178),
            'gross_margin': (113491094.58, 113491094.58, 81740841.47),
            'profit_dedt': (48861182.42, 45433513.28, 18544143.14, 27808141.59, 25067165.12, -4064300.49),
            'quick_ratio': (1.4439, 1.4077, 1.4212, 1.2896, 1.2571, 1.2081),
        }
        expected: dict[tuple[int, int, str], dict[int, float]] = {
            (920030, 20231231, 'quick_ratio'): {20240423: .3888, 20240829: .6559, 20251225: .6566},
            (920405, 20240331, 'profit_dedt'): {20240427: 29338388.13},
            (920519, 20220930, 'profit_dedt'): {20221220: 36695887.88},
            (920809, 20220930, 'profit_dedt'): {20231028: 711655593.30},
            (600086, 20221231, 'sell_exp'): {20230428: 0.},
            (600086, 20221231, 'stot_inflows_inv_act'): {20230428: 0.},
        }
        for field, values in versions.items():
            expected[920469, 20231231, field] = dict(zip((20240427, 20250430, 20260430), values[:3], strict=True))
            if len(values) == 6:
                expected[920469, 20240630, field] = dict(zip((20240829, 20250430, 20260430), values[3:], strict=True))
        accessors = {'income': financial_data.IS, 'cashflow': financial_data.CF, 'indicator': financial_data.INDI}
        with (PATH.conf / 'automation' / 'financial_pit_20261222.csv').open(encoding='utf-8') as stream:
            cases = list(csv.DictReader(stream))
        self.assertEqual(len(cases), 23)
        for case in cases:
            table, field = case['table'], case['field']
            access = accessors[table]
            secid, period, logged = (int(case[k]) for k in ('secid', 'end_date', 'ann_date'))
            with self.subTest(secid=secid, period=period, field=field):
                timeline = expected.pop((secid, period, field))
                raw = pd.DataFrame({
                    'secid': [secid, secid, secid, 600000], 'end_date': period, 'update_flag': '1',
                    access.ANN_DATA_COL: [logged, logged, 20261223, logged],
                    field: [*map(float, case['candidates'].replace('null', 'nan').split('|')), 19., 7.],
                }).set_index('end_date')
                with patch.object(access, 'gets', return_value=raw):
                    rows = financial_data._prepare_filings(access, (period,), table, field)
                previous = None
                for effective, value in timeline.items():
                    before = int((date.fromisoformat(str(effective)) - timedelta(days=1)).strftime('%Y%m%d'))
                    for day, target in ((before, previous), (effective, value)):
                        selected = financial_data._select_pit_rows(rows, field, day, table)[field]
                        self.assertEqual(selected.get((secid, period)), target)
                        if day >= logged:
                            self.assertEqual(selected[(600000, period)], 7.)
                    previous = value
                for day, target in ((20261222, previous), (20261223, 19.)):
                    selected = financial_data._select_pit_rows(rows, field, day, table)[field]
                    self.assertEqual(selected.get((secid, period)), target)
        self.assertFalse(expected)

    def test_december_vendor_selections_and_provisional_boundaries(self):
        path = PATH.conf / 'automation' / 'financial_pit_20261219.csv'
        with path.open(encoding='utf-8', newline='') as stream:
            cases = [r for r in csv.DictReader(stream) if r['review'] in ('supplement', 'provisional')]
        self.assertEqual(len(cases), 54)
        temporary = {
            (301090, 20200630, 'ebitda'): (20210930, 345758710.76),
            (600927, 20200630, 'ebitda'): (20201218, 10166472037.38),
            (688331, 20200930, 'ebit'): (20220315, -402643188.42),
            (601665, 20210331, 'ebitda'): (20210508, 713187000.),
        }
        for case in cases:
            table, field = case['table'], case['field']
            code = int(case['secid'])
            secid = 832317 if code == 688287 else code
            period, logged = int(case['end_date']), int(case['ann_date'])
            with self.subTest(secid=secid, period=period, field=field):
                filings = PATH.read_json(_ROOT / table / f'{secid}.json')['filings']
                vendor_day = 'f_ann_date' if table == 'income' else 'ann_date'
                matching = []
                for filing in filings:
                    source = filing.get('source')
                    if (filing['scope']['end_date'] == period and field in filing.get('fields', {})
                            and isinstance(source, dict) and source.get('vendor', {}).get(vendor_day) == str(logged)):
                        matching.append(filing)
                record, = matching
                entry = record['fields'][field]
                effective = record['scope']['ann_date']
                value = float(case['preferred_candidate'])
                self.assertIn(case['preferred_candidate'], case['candidates'].split('|'))
                self.assertEqual(entry['value'], value)
                self.assertGreater(date.fromisoformat(str(effective)), date.fromisoformat(record['published_at']))
                self.assertGreaterEqual(effective, logged)
                self.assertEqual(entry.get('vendor_ann_dates', []), [logged] if effective > logged else [])
                provisional = entry.get('source', record['source']).get('status') == 'provisional'
                self.assertEqual(provisional, case['review'] == 'provisional')
                if provisional:
                    self.assertEqual(temporary.pop((code, period, field)), (effective, value))

                access = financial_data.IS if table == 'income' else financial_data.INDI
                before = int((date.fromisoformat(str(effective)) - timedelta(days=1)).strftime('%Y%m%d'))
                later = int((date.fromisoformat(str(effective)) + timedelta(days=1)).strftime('%Y%m%d'))
                raw = pd.DataFrame({'secid': secid, 'update_flag': '1', 'end_date': period,
                                    access.ANN_DATA_COL: [logged, logged, later],
                                    field: [value, np.nan, value + 1]}).set_index('end_date')
                with patch.object(access, 'gets', return_value=raw):
                    prepared = financial_data._prepare_filings(access, (period,), table, field)
                for day, expected in ((before, None), (effective, value), (later, value + 1)):
                    result = financial_data._select_pit_rows(prepared, field, day, table)
                    self.assertEqual(result[field].get((secid, period)), expected)
        self.assertFalse(temporary)

    def test_revenue_reviews_do_not_backdate_restated_values(self):
        cases = [
            (920819, 20221231, 20230401, 20260110, 6.6576, 6.3821),
            (920819, 20231231, 20240426, 20260110, 4.7873, 4.6456),
            (920819, 20241231, 20250419, 20260110, 4.756, 4.6167),
            (920932, 20221231, 20230425, 20250430, 4.517, 4.4966),
            (920932, 20231231, 20240423, 20250430, 5.6974, 5.5142),
        ]
        # Even agreeing vendor rows can both carry a future restatement.
        raw = pd.DataFrame([dict(secid=s, end_date=p, ann_date=d, update_flag=1, revenue_ps=new)
                            for s, p, d, _, _, new in cases] * 2).set_index('end_date')
        original = raw.copy()
        with patch.object(DATAVENDOR.INDI, 'gets', return_value=raw):
            for secid, period, first, revised, old, new in cases:
                for day, expected in [(first, old), (revised - 1, old), (revised, new)]:
                    actual = DATAVENDOR.INDI.acc('revenue_ps', day, 5, year_only=True)
                    self.assertEqual(actual.at[(secid, period), 'revenue_ps'], expected)
                before = int((pd.Timestamp(str(first)) - pd.Timedelta(days=1)).strftime('%Y%m%d'))
                self.assertNotIn((secid, period), DATAVENDOR.INDI.acc('revenue_ps', before, 5, year_only=True).index)
        pd.testing.assert_frame_equal(raw, original)

    def test_revenue_only_restatement_accepts_only_original_unambiguous_share_count(self):
        original = dict(secid=1, end_date=20231231, ann_date=20240430, update_flag=1)
        candidates = pd.DataFrame([dict(original, revenue_ps=v) for v in (4., 5.)])
        filing = dict(original, f_ann_date=20240430, report_type=1)
        shares = pd.DataFrame([dict(filing, total_share=10.)])
        income = pd.DataFrame([dict(filing, revenue=50.), dict(filing, f_ann_date=20250430, revenue=40.)])
        with (patch.object(DATAVENDOR.IS, 'get', return_value=income),
              patch.object(DATAVENDOR.BS, 'get', return_value=shares) as load):
            def value(day):
                return financial_data._select_pit_rows(candidates, 'revenue_ps', day, 'indicator').iat[0, 0]

            self.assertEqual(value(20250429), 5.)
            self.assertEqual(value(20250430), 4.)
            for invalid in [shares.assign(ann_date=20240429), shares.assign(f_ann_date=20250501),
                            pd.concat([shares, shares.assign(total_share=8.)]),
                            pd.concat([shares, shares.assign(f_ann_date=20250101, total_share=8.)])]:
                load.return_value = invalid
                self.assertTrue(pd.isna(value(20250430)))

    def test_2024_futures_inventory_uses_original_then_restatement(self):
        balance = DATAVENDOR.BS
        period = 20241231
        filings = ((600927, 20250424, 945616394.44), (603093, 20250311, 204125849.26))
        raw = pd.DataFrame([
            dict(secid=secid, end_date=period, f_ann_date=announced, update_flag=0,
                 comp_type=kind, inventories=value, total_assets=1000.)
            for secid, announced, amount in filings
            for kind, value in ((2, np.nan), (7, amount))
        ]).set_index('end_date')
        before = raw.copy()
        cases = {
            600927: [(20250423, None), (20250424, 945616394.44), (20251206, 945616394.44), (20251207, None)],
            603093: [(20250310, None), (20250311, 204125849.26), (20251023, 204125849.26), (20251024, 23739608.58)],
        }
        supplements = FinancialSupplements(_ROOT, {'balance': 'f_ann_date', 'income': 'f_ann_date',
                                                   'cashflow': 'f_ann_date', 'indicator': 'ann_date'})
        with (patch.object(FDataAccess, 'supplements', supplements),
              patch.object(balance, 'gets', return_value=raw)):
            for secid, observations in cases.items():
                for day, expected in observations:
                    with self.subTest(secid=secid, day=day):
                        key = (secid, period)
                        actual = balance.acc('inventories', day, lastn=8)['inventories'].get(key)
                        if expected is None:
                            self.assertTrue(pd.isna(actual))
                        else:
                            self.assertEqual(actual, expected)
                assets = balance.acc('total_assets', observations[-1][0], lastn=8)['total_assets']
                self.assertEqual(assets.at[(secid, period)], 1000.)
            withdrawn = balance.qtr('inventories', 20251207, lastn=8)['inventories']
            self.assertTrue(pd.isna(withdrawn.at[(600927, period)]))
        pd.testing.assert_frame_equal(raw, before)

    def test_opening_capital_uses_reviewed_vendor_date_exclusions(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            PATH.dump_json({
                'scope': {'secid': 920030, 'end_date': 20241231, 'ann_date': 20250426},
                'source': 'reviewed historical balance sheet',
                'fields': {'invest_capital': {'value': 80.0, 'vendor_ann_dates': [20250427]}},
            }, root / 'indicator' / '20241231-920030-20250426.json')
            supplements = FinancialSupplements(root, {'indicator': 'ann_date'})
            annual = pd.DataFrame([{
                'secid': 920030, 'ann_date': 20250427, 'end_date': 20241231, 'update_flag': 1, 'invest_capital': 120.,
            }]).set_index('end_date')
            with (patch.object(FDataAccess, 'supplements', supplements),
                  patch.object(DATAVENDOR.INDI, 'gets', return_value=annual)):
                group = pd.DataFrame({'secid': [920030]})
                opening = financial_data._with_opening_capital(group, 20250823, 20250630)
                self.assertEqual(opening.at[0, 'opening_capital'], 80.)

    def test_per_share_panel_refreshes_when_balance_sheet_evidence_changes(self):
        dates = pd.Index([20250425, 20250426])

        def disclosure(access, quarters):
            return np.array([20250426 if access is DATAVENDOR.BS else 20250425])

        def latest(expression, method, day):
            return pd.Series({920030: 13.2293 if day == 20250425 else np.nan})

        with (patch.object(financial_data, '_disclosure_dates', side_effect=disclosure),
              patch.object(financial_data, '_latest_observation', side_effect=latest)):
            panel = financial_data.FinData.latest_panel('indi@revenue_ps@acc', dates)
        self.assertEqual(panel.at[20250425, 920030], 13.2293)
        self.assertTrue(pd.isna(panel.at[20250426, 920030]))

    def test_reviewed_disclosure_dates_control_pit_without_changing_vendor_rows(self):
        indicator = DATAVENDOR.INDI
        self.addCleanup(indicator.clear_all)
        indicator.clear_all()
        filings = {
            20241231: pd.DataFrame([
                dict(secid=920152, ts_code='831152.BJ', ann_date=20250428, update_flag=1, ocfps=0.3381),
                dict(secid=920152, ts_code='831152.BJ', ann_date=20250429, update_flag=1, ocfps=0.1949),
                dict(secid=920152, ts_code='920152.BJ', ann_date=20250429, update_flag=1, ocfps=0.3381),
                dict(secid=920152, ts_code='920152.BJ', ann_date=20260428, update_flag=1, ocfps=0.3381),
                dict(secid=1, ts_code='000001.SZ', ann_date=20250428, update_flag=1, ocfps=0.25),
            ]),
            20250630: pd.DataFrame([
                dict(secid=920152, ts_code='831152.BJ', ann_date=20250829, update_flag=1, ocfps=-0.0503),
                dict(secid=920152, ts_code='920152.BJ', ann_date=20250829, update_flag=1, ocfps=-0.0380),
            ]),
            20220930: pd.DataFrame([
                dict(secid=920809, ts_code='830809.BJ', ann_date=20231028, update_flag=1,
                     assets_to_eqt=2.5704, debt_to_assets=60.10, debt_to_eqt=1.5189, bps=4.),
                dict(secid=920809, ts_code='920809.BJ', ann_date=20231028, update_flag=1,
                     assets_to_eqt=2.501, debt_to_assets=59., debt_to_eqt=1.501, bps=4.),
                dict(secid=920809, ts_code='920809.BJ', ann_date=20240101, update_flag=1,
                     assets_to_eqt=2.6, debt_to_assets=60., debt_to_eqt=1.6, bps=5.),
            ]),
        }
        snapshots = {period: frame.copy() for period, frame in filings.items()}
        with patch.object(DB, 'load', side_effect=lambda _, table, period, **__: (
            filings.get(period, pd.DataFrame()) if table == 'indicator' else pd.DataFrame()
        )):
            annual, interim = (920152, 20241231), (920152, 20250630)
            before = indicator.acc('ocfps', 20250428, lastn=8)
            self.assertNotIn(annual, before.index)
            self.assertEqual(before.at[(1, 20241231), 'ocfps'], 0.25)
            self.assertEqual(indicator.acc('ocfps', 20250429, lastn=8).at[annual, 'ocfps'], 0.1949)
            self.assertNotIn(interim, indicator.acc('ocfps', 20250828, lastn=8).dropna().index)
            before_correction = indicator.acc('ocfps', 20260428, lastn=8)
            self.assertEqual(before_correction.at[annual, 'ocfps'], 0.1949)
            self.assertEqual(before_correction.at[interim, 'ocfps'], -0.0503)
            corrected = indicator.acc('ocfps', 20260429, lastn=8)
            self.assertEqual(corrected.at[annual, 'ocfps'], 0.3381)
            self.assertEqual(corrected.at[interim, 'ocfps'], -0.0380)
            self.assertIn(20260429, financial_data._disclosure_dates(indicator, (20250630,)))

            anda = 920809, 20220930
            for field, verified, later in (
                ('assets_to_eqt', 2.4445, 2.6), ('debt_to_assets', 59.0925, 60.), ('debt_to_eqt', 1.4445, 1.6),
            ):
                self.assertNotIn(anda, indicator.acc(field, 20221202, lastn=8).index)
                self.assertEqual(indicator.acc(field, 20221203, lastn=8).at[anda, field], verified)
                self.assertEqual(indicator.acc(field, 20231028, lastn=8).at[anda, field], verified)
                self.assertEqual(indicator.acc(field, 20240101, lastn=8).at[anda, field], later)
            self.assertEqual(indicator.acc('bps', 20231028, lastn=8).at[anda, 'bps'], 4.)

            for period, frame in snapshots.items():
                pd.testing.assert_frame_equal(filings[period], frame)

            indicator.clear_all()
            filings.clear()
            self.assertEqual(indicator.acc('ocfps', 20260429, lastn=8).at[annual, 'ocfps'], 0.3381)
            self.assertIn(20260429, financial_data._disclosure_dates(indicator, (20250630,)))

    def test_pit_date_cannot_precede_local_publication_date(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'indicator' / '20241231-920152-20260428.json'
            scope = {'secid': 920152, 'end_date': 20241231, 'ann_date': 20260428}
            correction = {'value': 0.3381, 'vendor_ann_dates': [20260428, 20260430]}
            record = {'scope': scope, 'source': 'reviewed filing', 'fields': {'ocfps': correction}}
            for published_at, expected in (
                ('2026-04-28T18:00:00', 'require a UTC offset'),
                ('2026-04-28T18:00:00-04:00', 'date precedes publication'),
            ):
                PATH.dump_json({**record, 'published_at': published_at}, path, overwrite=True)
                with self.assertRaisesRegex(ValueError, expected):
                    FinancialSupplements(root, {'indicator': 'ann_date'})
            scope['ann_date'] = 20260429
            correction['published_at'] = '2026-04-28T18:00:00+08:00'
            PATH.dump_json(record, path, overwrite=True)
            loaded = FinancialSupplements(root, {'indicator': 'ann_date'})
            self.assertEqual(loaded.field_rows('indicator', 'ocfps', (20241231,)).iloc[0].ocfps, 0.3381)

    def test_bundled_and_legacy_field_records_match_and_duplicates_fail(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            legacy = root / 'legacy'
            modern = root / 'modern'
            legacy.mkdir()
            csv_text = (
                'table,secid,end_date,ann_date,field,value,update_flag,source,published_at,vendor_ann_dates\n'
                'indicator,920152,20241231,20260429,ocfps,0.3381,99,reviewed filing,2026-04-28,20260428\n'
                'indicator,920152,20241231,20260501,ocfps,withdrawn,99,withdrawal\n'
            )
            (legacy / 'fields.csv').write_text(csv_text)
            filings = []
            for day, field in (
                (20260429, dict(value=0.3381, source='reviewed filing', published_at='2026-04-28',
                                vendor_ann_dates=[20260428])),
                (20260501, dict(value='withdrawn', source='withdrawal')),
            ):
                filing = {
                    'scope': {'secid': 920152, 'end_date': 20241231, 'ann_date': day},
                    'fields': {'ocfps': field},
                }
                filings.append(filing)
                PATH.dump_json(filing, modern / 'indicator' / f'20241231-920152-{day}.json')
            bundled = root / 'bundled'
            PATH.dump_json({'filings': filings}, bundled / 'indicator' / '920152.json')
            announcement_fields = {'indicator': 'ann_date'}
            bundled_loader = FinancialSupplements(bundled, announcement_fields)
            dates = (20241231,)
            table, field = 'indicator', 'ocfps'
            vendor = pd.DataFrame([
                dict(secid=920152, end_date=20241231, ann_date=20260428, _flag=1, ocfps=0.3381),
                dict(secid=1, end_date=20241231, ann_date=20260428, _flag=1, ocfps=0.4),
            ])
            for previous in (legacy, modern):
                with self.subTest(previous=previous.name):
                    previous_loader = FinancialSupplements(previous, announcement_fields)
                    pd.testing.assert_frame_equal(previous_loader.field_rows(table, field, dates),
                                                  bundled_loader.field_rows(table, field, dates))
                    self.assertEqual(previous_loader.events(table, dates), bundled_loader.events(table, dates))
                    pd.testing.assert_frame_equal(previous_loader.exclude_vendor_fields(table, field, vendor),
                                                  bundled_loader.exclude_vendor_fields(table, field, vendor))
            (bundled / 'fields.csv').write_text(csv_text)
            with self.assertRaisesRegex(ValueError, 'Duplicate field supplement'):
                FinancialSupplements(bundled, announcement_fields)
            PATH.dump_json({'filings': filings}, modern / 'indicator' / '920152.json')
            with self.assertRaisesRegex(ValueError, 'duplicate filing scope'):
                FinancialSupplements(modern, announcement_fields)

    def test_bundle_requires_nonempty_filings_for_its_filename_secid(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'indicator' / '920152.json'
            PATH.dump_json({'filings': []}, path)
            with self.assertRaisesRegex(ValueError, 'nonempty filings array'):
                FinancialSupplements(root, {'indicator': 'ann_date'})
            PATH.dump_json({'filings': [{
                'scope': {'secid': 920809, 'end_date': 20220930, 'ann_date': 20221203},
                'source': 'reviewed filing',
                'fields': {'debt_to_eqt': {'value': 1.4445}},
            }]}, path, overwrite=True)
            with self.assertRaisesRegex(ValueError, 'filing secid 920809 does not match its filename'):
                FinancialSupplements(root, {'indicator': 'ann_date'})

    def test_startup_balance_supplement_is_visible_from_its_announcement(self):
        period = 20191231
        row = _supplement_row('balance', 600816, period, 20200430)
        original = pd.DataFrame([
            dict(row, update_flag='1'),
            dict(row, update_flag='1', comp_type='2', money_cap=None),
            dict(row, update_flag='0', f_ann_date='20200601', money_cap=230000000.),
            dict(row, update_flag='1', secid=123, ts_code='000123.SZ', money_cap=100.),
        ])
        snapshot = original.copy()
        bs = DATAVENDOR.BS
        bs.clear_all()
        self.addCleanup(bs.clear_all)
        with patch.object(DB, 'load', side_effect=lambda _, key, day, **__: (
                original if (key, day) == ('balance', period) else pd.DataFrame())):
            loaded = bs.get(period, 'balance', rename_date_key='end_date')
            self.assertEqual(loaded['update_flag'].tolist(), ['1', '1', '0', '1', '99'])
            self.assertEqual(int(loaded.index[-1]), period)
            key = 600816, period
            self.assertNotIn(key, bs.acc('money_cap', 20200429, lastn=4).index)
            result = bs.acc('money_cap', 20200430, lastn=4)
            self.assertEqual(result.at[key, 'money_cap'], 222211158.60)
            self.assertEqual(result.at[(123, period), 'money_cap'], 100.)
            self.assertEqual(bs.acc('money_cap', 20200601, lastn=4).at[key, 'money_cap'], 230000000.)
        pd.testing.assert_frame_equal(original, snapshot)

    def test_indicator_supplement_preserves_original_code_and_disclosure_date(self):
        period, announced, secid = 20240630, 20240829, 302132
        row = _supplement_row('indicator', secid, period, announced)
        self.assertEqual(row['ts_code'], '300114.SZ')
        original = pd.DataFrame([
            dict(row, update_flag='1'),
            dict(row, update_flag='1', ts_code='302132.SZ', fcfe=-85728135.5448),
            dict(row, update_flag='1', ann_date='20241031', fcfe=-84000000.),
            dict(row, update_flag='1', secid=123, ts_code='000123.SZ', fcfe=100.),
        ])
        indicator = DATAVENDOR.INDI
        self.addCleanup(indicator.clear_all)
        with patch.object(financial_data, '_warn_pit_conflict') as warn:
            for frame in (original, original.iloc[::-1]):
                indicator.clear_all()
                snapshot = frame.copy()
                with patch.object(DB, 'load', side_effect=lambda _, key, day, **__: (
                        frame if (key, day) == ('indicator', period) else pd.DataFrame())):
                    key = secid, period
                    self.assertNotIn(key, indicator.acc('fcfe', 20240828, lastn=4).index)
                    visible = indicator.acc('fcfe', announced, lastn=4)['fcfe']
                    self.assertEqual(visible.at[key], -85801602.4548)
                    self.assertEqual(visible.at[(123, period)], 100.)
                    self.assertEqual(indicator.acc('fcfe', 20241031, lastn=4)['fcfe'].at[key], -84000000.)
                pd.testing.assert_frame_equal(frame, snapshot)
        warn.assert_not_called()

    def test_cashflow_uses_its_actual_date_and_cannot_leak_to_another_partition(self):
        period, announced = 20240930, 20241028
        row = {'end_date': str(period), 'secid': 123, 'ann_date': '20241025',
               'f_ann_date': str(announced), 'update_flag': 99, 'n_cashflow_act': 42.}
        record = {'scope': {'end_date': period, 'secid': 123, 'ann_date': announced}, 'row': row}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            PATH.dump_json(record, root / 'cashflow' / 'reviewed.json')
            supplements = FinancialSupplements(root, {'cashflow': 'f_ann_date'})
            original = pd.DataFrame([dict(row, update_flag=1, n_cashflow_act=41.)])
            with (patch.object(FDataAccess, 'supplements', supplements),
                  patch.object(DB, 'load', return_value=original)):
                patched = DATAVENDOR.CF.data_loader(period, 'cashflow')
                self.assertEqual(patched['n_cashflow_act'].tolist(), [41., 42.])
                self.assertEqual(patched['update_flag'].tolist(), [1, 99])
                self.assertIs(DATAVENDOR.CF.data_loader(20241231, 'cashflow'), original)
                self.assertIs(DATAVENDOR.IS.data_loader(period, 'income'), original)
            self.assertEqual(supplements.append('cashflow', period, pd.DataFrame()).to_dict('records'), [row])

    def test_per_share_conflicts_require_visible_consolidated_statements(self):
        period, announced, secid = 20241231, 20250426, 920030
        indicator = dict(secid=secid, ts_code='838030.BJ', end_date=period, ann_date=announced, update_flag=1)
        filing = dict(indicator, f_ann_date=announced, report_type=1, update_flag=0)
        values = {'revenue_ps': 13.2293, 'diluted2_eps': 0.031, 'ocfps': -0.25}
        sources = {
            'balance': pd.DataFrame([dict(filing, total_share=10000)]),
            'income': pd.DataFrame([dict(filing, revenue=132293., n_income_attr_p=310.)]),
            'cashflow': pd.DataFrame([dict(filing, n_cashflow_act=-2500.)]),
        }
        rows = pd.DataFrame([dict(indicator, **values), dict(
            indicator, ts_code='920030.BJ', **{field: value / 2 for field, value in values.items()},
        )])
        access = {key: Mock(supplements=None) for key in sources}
        for key, frame in sources.items():
            access[key].get.return_value = frame
        with (patch.dict(financial_data._STATEMENTS, access),
              patch.object(financial_data, '_warn_pit_conflict') as warn):
            for field, value in values.items():
                before = financial_data._select_pit_rows(rows, field, announced - 1, 'indicator')
                self.assertTrue(before.empty)
                for candidates in (rows, rows.iloc[::-1]):
                    resolved = financial_data._select_pit_rows(candidates, field, announced, 'indicator')
                    self.assertEqual(resolved.at[(secid, period), field], value)
            warn.assert_not_called()
            balance = sources['balance']
            for invalid in (
                balance.assign(f_ann_date=announced + 1),
                balance.assign(report_type=2),
                balance.assign(end_date=20231231),
                pd.concat([balance, balance.assign(total_share=20000)], ignore_index=True),
            ):
                access['balance'].get.return_value = invalid
                result = financial_data._select_pit_rows(rows, 'revenue_ps', announced, 'indicator')
                self.assertTrue(pd.isna(result.at[(secid, period), 'revenue_ps']))

    def test_invalid_and_duplicate_scopes_are_rejected_during_loading(self):
        record = {'scope': {'end_date': 20240930, 'secid': 123, 'ann_date': 20241028},
                  'row': {'end_date': '20240930', 'secid': 123, 'f_ann_date': '20241025', 'update_flag': 99}}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'income' / 'first.json'
            PATH.dump_json(record, path)
            with self.assertRaisesRegex(ValueError, 'f_ann_date does not match'):
                FinancialSupplements(root, {'income': 'f_ann_date'})
            record['row']['f_ann_date'] = '20241028'
            record['row']['secid'] = '123'
            PATH.dump_json(record, path, overwrite=True)
            with self.assertRaisesRegex(ValueError, 'secid does not match'):
                FinancialSupplements(root, {'income': 'f_ann_date'})
            record['row']['secid'] = 123
            PATH.dump_json(record, path, overwrite=True)
            PATH.dump_json(record, path.with_name('second.json'))
            with self.assertRaisesRegex(ValueError, 'duplicate filing scope'):
                FinancialSupplements(root, {'income': 'f_ann_date'})
