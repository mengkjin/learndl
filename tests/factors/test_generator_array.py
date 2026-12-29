"""Differential checks for common generators and default-parameter fallback."""

from contextlib import ExitStack
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np
import pandas as pd
from tests.factors.test_t50_array import Market, assert_groups
from src.res.portfolio.construction.builder import PortfolioGroupBuilder
from src.res.portfolio.construction.generator_array import run_generator
from src.res.portfolio.construction.prepared_market import prepare_market, PreparedMarket
from src.res.factor.core.classes.alpha_source import AlphaComponent


class GeneratorArrayTest(TestCase):
    def test_delisted_holdings_exit_at_rebalance_and_cash_round_trips(self):
        from src.data.util.prices import adjusted
        from src.res.portfolio import Portfolio

        market = Market(days=5)
        first = int(market.dates[0])
        # Listed on the second signal day, delisted on its execution day.
        description = pd.DataFrame({
            "secid": market.ids, "list_dt": 20000101, "delist_dt": first + 2,
        })
        with ExitStack() as stack, TemporaryDirectory() as tmp:
            market.install(stack, listing_filter=True)
            stack.enter_context(patch.object(adjusted, "cached_listing_description", return_value=description))
            from types import SimpleNamespace

            stack.enter_context(patch.object(
                adjusted.CALENDAR, "td", side_effect=lambda date, offset=0: SimpleNamespace(
                    as_int=lambda: int(date) + offset),
            ))
            old, new = market.group(models=1), market.group(models=1)
            a, b = run_generator(old, "legacy"), run_generator(new, "array")
            assert_groups(self, old, new, a, b)
            builder = old.builders[0]
            ports = builder.portfolio.ports
            self.assertGreater(len(ports[first]), 0)
            self.assertEqual(len(ports[first + 1]), 0)
            self.assertTrue(ports[first + 1].exists)
            account = builder.account.df
            row = account.loc[account["model_date"].eq(first + 1)]
            turn = row["turn"].item()
            self.assertGreater(turn, 0.)
            self.assertAlmostEqual(
                row["pf"].item(), row["pf_open"].item() - turn * builder.account.config.trade_cost,
            )
            path = Path(tmp) / "cash.feather"
            builder.portfolio.save(path)
            restored = Portfolio.load(path).ports[first + 1]
            self.assertTrue(restored.exists)
            self.assertEqual(len(restored), 0)
            self.assertEqual(restored.value, ports[first + 1].value)

    def test_optimizer_returns_cash_when_execution_universe_is_empty(self):
        from types import SimpleNamespace

        from src.data.util.prices import adjusted
        from src.res.portfolio.optimizer.optim import OptimizedPortfolioCreator
        from src.res.core.alpha import Amodel
        from src.res.portfolio import Port
        from src.res.risk import RISK_MODEL

        signal = 20260102
        description = pd.DataFrame({'secid': [1], 'list_dt': [20000101], 'delist_dt': [20260105]})
        alpha = Amodel(signal, np.array([1.]), np.array([1]))
        old = Port.create([1], [1.], date=signal, value=17.)
        with (patch.object(adjusted, 'cached_listing_description', return_value=description),
              patch.object(RISK_MODEL, 'get_model', return_value=SimpleNamespace(universe=np.array([1])))):
            creator = OptimizedPortfolioCreator('cash', vb_level='never')
            result = creator.create(signal, alpha, init_port=old)
        self.assertTrue(result.port.exists)
        self.assertEqual(len(result.port), 0)
        self.assertEqual(result.port.value, 17.)
        self.assertEqual(result.port.turnover(old), 1.)

    def test_four_generators_and_parameter_fallback(self):
        market = Market(days=7)
        with ExitStack() as stack:
            market.install(stack)
            seed = market.group(models=2)
            # Distinct external signal, supplied through the real component API.
            original = AlphaComponent.get_alpha_model
            stack.enter_context(
                patch.object(
                    AlphaComponent,
                    "get_alpha_model",
                    autospec=True,
                    side_effect=lambda comp, dates: (
                        seed.alpha_models[1]
                        if isinstance(comp.input, str)
                        else original(comp, dates)
                    ),
                )
            )
            for category in ("top", "screen", "revscreen", "reinforce"):

                def group(**kw):
                    return PortfolioGroupBuilder(
                        category,
                        [seed.alpha_models[0]],
                        seed.benchmarks,
                        analytic=False,
                        attribution=False,
                        trade_engine="yale",
                        start=int(market.dates[0]),
                        end=int(market.dates[-1]),
                        vb_level="never",
                        alpha_source=AlphaComponent,
                        **kw,
                    )

                old, new = group(), group()
                a, b = run_generator(old, "legacy"), run_generator(new, "array")
                assert_groups(self, old, new, a, b)
                changed = group(screen_ratio=0.6)
                with patch.object(changed, "build", wraps=changed.build) as build:
                    run_generator(changed, "auto")
                    build.assert_called_once()

    def test_prepared_quotes_equal_and_revision_rejected(self):
        market = Market(days=4)
        with ExitStack() as stack, TemporaryDirectory() as tmp:
            market.install(stack)
            revision = {"value": 1}
            stack.enter_context(
                patch(
                    "src.res.portfolio.construction.prepared_market.fingerprints",
                    side_effect=lambda dates: dict(revision),
                )
            )
            report = prepare_market(tmp, market.dates)
            self.assertGreater(report["bytes"], 0)
            prepared = PreparedMarket(tmp)
            for date in market.dates:
                quote = prepared.quote(int(date), int(date) + 1, "open")
                assert quote is not None
                ids, values = quote
                q = market.quote(date, date + 1, price1="open").sort_index()
                np.testing.assert_array_equal(ids, q.index)
                np.testing.assert_allclose(values, q.ret, equal_nan=True)
            self.assertIsNone(
                prepared.quote(int(market.dates[0]), int(market.dates[-1]), "close")
            )
            old, new = market.group(models=1), market.group(models=1)
            a = run_generator(old, "legacy")
            with patch.object(
                PreparedMarket, "quote", autospec=True, side_effect=PreparedMarket.quote
            ) as quote:
                b = run_generator(new, "array", prepared_root=tmp)
                self.assertTrue(
                    any(
                        call.args[2] == call.args[1] + 1
                        for call in quote.call_args_list
                    )
                )
            assert_groups(self, old, new, a, b)
            revision["value"] = 2
            with self.assertRaises(ValueError):
                PreparedMarket(tmp)
            fallback = market.group(models=1)
            with patch.object(fallback, "build", wraps=fallback.build) as build:
                run_generator(fallback, "auto", prepared_root=tmp)
                build.assert_called_once()

    def test_resume_and_sparse_periods(self):
        from src.proj import Save

        market = Market(days=10)
        with ExitStack() as stack, TemporaryDirectory() as tmp:
            market.install(stack, resume=True)
            stack.enter_context(
                patch(
                    "src.res.portfolio.construction.prepared_market.fingerprints", return_value={}
                )
            )
            prepared = Path(tmp) / "market"
            prepare_market(prepared, market.dates)
            for dates in (market.dates[:6], market.dates[4:], market.dates[4:]):
                groups = []
                frames = []
                for mode in ("legacy", "array"):
                    group = market.group(
                        dates, models=1, resume=True, resume_path=Path(tmp) / mode
                    )
                    frames.append(
                        run_generator(
                            group,
                            mode,
                            prepared_root=prepared if mode == "array" else None,
                            block_days=3,
                        )
                    )
                    Save.async_wait_all(caller_name="generator_resume_test")
                    groups.append(group)
                assert_groups(self, *groups, *frames)
            old, new = (
                market.group(market.dates[::3], models=1),
                market.group(market.dates[::3], models=1),
            )
            a = run_generator(old, "legacy")
            market.quote_calls.clear()
            b = run_generator(new, "array", prepared_root=prepared)
            self.assertTrue(
                any(end > begin + 1 for begin, end, _ in market.quote_calls)
            )
            assert_groups(self, old, new, a, b)

    def test_fresh_fmp_saves_native_holdings_and_account_for_resume(self):
        from src.res.factor.api import FactorTestAPI
        from src.res.factor.analytic.fmp_t50 import T50FMPTest
        from src.res.factor.core import StockFactor
        from src.res.portfolio import Portfolio
        from src.res.portfolio.portfolio_accountant import PortfolioAccount

        market = Market(days=7)
        with ExitStack() as stack, TemporaryDirectory() as tmp:
            market.install(stack, resume=True)
            def proceed(test, factor, benchmarks, *, plot=True):
                group = market.group(factor.date, models=1, resume=test.resume, resume_path=test.resume_path)
                run_generator(group, 'legacy')
                test.portfolio_group = group
            stack.enter_context(patch.object(T50FMPTest, 'proceed', proceed))
            for dates in (market.dates, market.dates[2:]):
                factor = Mock(spec=StockFactor, date=dates)
                test = FactorTestAPI.run_test('t50', factor, test_path=tmp, resume=False, save_resumable=True)
                assert isinstance(test, T50FMPTest)
                builder = test.portfolio_group.builders[0]
                assert builder.resume_path_portfolio is not None
                stored = Portfolio.load(builder.resume_path_portfolio)
                self.assertEqual(set(stored.port_date), set(dates))
                pd.testing.assert_frame_equal(PortfolioAccount.load(builder.resume_path_account).df,
                                              builder.account.df)
            self.assertEqual(T50FMPTest.last_portfolio_date(tmp), market.dates[-1])

    def test_fmp_preserves_changed_nbest(self):
        import importlib
        from types import SimpleNamespace

        for kind in ("t50", "screen", "revscreen", "reinforce"):
            module = importlib.import_module(f"src.res.factor.analytic.fmp_{kind}")
            cls = next(
                v
                for k, v in vars(module).items()
                if isinstance(v, type) and k.endswith("FMPTest")
            )
            obj = SimpleNamespace(kwargs={"n_best": 20})
            cls.update_kwargs(obj)
            self.assertEqual(obj.kwargs["n_best"], 20)

    def test_changed_parameter_never_opens_prepared_pack(self):
        market = Market(days=3)
        with ExitStack() as stack:
            market.install(stack)
            group = market.group(turn_control=0.2, models=1)
            with patch(
                "src.res.portfolio.construction.prepared_market.PreparedMarket",
                side_effect=AssertionError("must not load mismatched pack"),
            ):
                with patch.object(group, "build", wraps=group.build) as build:
                    run_generator(group, "auto", prepared_root="unused")
                    build.assert_called_once()
