"""Check the saved model details and the model management table."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.automation.paths import ROOT
from src.res.model.workflow.model_management.details import model_details, saved_model_config
from src.shared.model_manifest import ModelManifest

if os.environ.get('LEARNDL_TEST_BROWSER'):
    from playwright.sync_api import Route, expect, sync_playwright

__all__ = []


class ModelManagementDetailsTest(unittest.TestCase):
    def test_config_counts_and_input_details_use_saved_build_files(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            (base / 'configs').mkdir()
            (base / 'metadata').mkdir()
            (base / 'configs/model.yaml').write_text(
                'model.submodels: [best, swa]\ninput.type: combo\ninput.combo.types: [data, hidden, final]\n'
                'input.data.types: day+market63\ninput.hidden.types: [source_a, source_b]\n'
                'input.final.types: [model_pred@source_a]\ninput.factor.types: [disabled]\n',
            )
            (base / 'configs/algo.gru.yaml').write_text('hidden_dim: [64, 128]\ndropout: 0.1\n')
            ModelManifest({'0:20250102:best': {}, '0:20250102:swa': {}, '1:20250103:best': {}}).write(
                base / 'metadata/model_manifest.json',
            )
            row = dict(path=str(base), module='gru', module_type='nn', short='no')
            self.assertEqual(model_details(row, {}), {
                'model_num': 2, 'model_dates': 2, 'submodels': ['best', 'swa'],
                'input_type': 'combo', 'input_details': ['day', 'market63', 'source_a', 'source_b', 'model_pred@source_a'],
                'has_model_config': True,
            })
            config = saved_model_config(row)
            self.assertEqual(config['algo.gru.yaml']['hidden_dim'], [64, 128])
            self.assertEqual(config['model.yaml']['model.submodels'], ['best', 'swa'])
            self.assertEqual(model_details(row | {'short': 'yes'}, {})['model_num'], 1)

    def test_older_builds_can_use_local_archive_dates_or_report_missing_metadata(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            row = dict(path=str(base), module='gru')
            self.assertIsNone(model_details(row, {})['model_dates'])
            self.assertEqual(saved_model_config(row), {})
            for name in ('0/20250102/best', '1/20250102/best', '1/20250103/swa'):
                (base / 'archive' / name).mkdir(parents=True)
            details = model_details(row, {'initial_training': {'fit_members': [0, 1]}})
            self.assertEqual(details['model_dates'], 2)
            self.assertEqual(details['model_num'], 2)
            self.assertFalse(details['has_model_config'])

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_expand_filter_resize_hover_and_view_model_parameters(self):
        source = ROOT / 'src/api/learndl_monitor'
        long_input = 'long_model_input_' * 14
        html = ('<meta charset="utf-8"><style>body{max-width:760px;margin:0}' + (source / 'artifact_library.css').read_text() + '</style>'
                '<p id="management-error"></p><section id="management"></section><script>'
                + (source / 'artifact_library.js').read_text()
                + "\nconst library=mountArtifactLibrary(document.body,{token:'test',managing:true,language:'en'});"
                  "library.load()</script>")
        fields = dict(host='local', host_display='local', model_id='model', build='build1', module='gru',
                      module_type='nn', stage='production', short='no', input_type='hidden',
                      model_dates=11, model_num=2, submodels=['best', 'swa'], input_details=[long_input],
                      external=False, has_model_config=True)
        requests = []

        def fixture(route: Route):
            address = route.request.url
            if '/api/model-management' in address:
                requests.append(address)
                if 'config=' in address:
                    route.fulfill(json={'config': {'model.yaml': {'model.submodels': ['best', 'swa']},
                                                   'algo.gru.yaml': {'hidden_dim': [32], 'knobs': {'dropout': 0.1},
                                                                     'long_values': list(range(60))}}})
                else:
                    route.fulfill(json={'records': [fields | dict(id='first', name='nn@gru@first', short_name='first'),
                                                    fields | dict(id='second', name='nn@gru@second', short_name='second',
                                                                  model_num=1, input_type='data', input_details=['day'])]})
            else:
                route.fulfill(content_type='text/html', body=html)

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            page.route('**/*', fixture)
            page.goto('http://fixture.test/manage')
            page.get_by_role('button', name='Show more columns').click()
            expect(page.get_by_role('columnheader', name='Model dates')).to_be_visible()
            table = page.locator('.management-table')
            self.assertTrue(table.evaluate('el => el.scrollWidth > el.clientWidth'))
            expect(page.get_by_text(long_input, exact=True)).to_have_attribute('title', long_input)
            page.locator('.catalog-filters summary').click()
            page.get_by_role('spinbutton', name='Model count').fill('2')
            expect(table.locator('tbody tr')).to_have_count(1)
            handle = page.get_by_role('separator', name='Resize column · Name', exact=True)
            initial = handle.get_attribute('aria-valuenow')
            bounds = handle.bounding_box()
            assert bounds is not None and initial is not None
            x, y = bounds['x'] + bounds['width'] / 2, bounds['y'] + bounds['height'] / 2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x + 60, y)
            page.mouse.up()
            expect(handle).to_have_attribute('aria-valuenow', str(int(initial) + 60))
            table.get_by_role('button', name='View', exact=True).click()
            dialog = page.get_by_role('dialog')
            expect(dialog).to_contain_text('hidden_dim')
            expect(dialog).to_contain_text('model.submodels')
            pair = dialog.locator('dt').filter(has_text='hidden_dim')
            value = dialog.locator('dt:has-text("hidden_dim") + dd')
            expect(value).to_have_text('[32]')
            expect(dialog.locator('dt:has-text("knobs") + dd')).to_have_text('{"dropout": 0.1}')
            typography = '(el) => [getComputedStyle(el).fontFamily, getComputedStyle(el).fontSize]'
            self.assertEqual(pair.evaluate(typography), value.locator('span').evaluate(typography))
            self.assertLessEqual(value.evaluate('el => el.clientHeight / parseFloat(getComputedStyle(el).lineHeight)'), 1.1)
            long_list = dialog.locator('dt:has-text("long_values") + dd')
            long_list.get_by_text('60 entries', exact=True).click()
            expect(long_list.get_by_text('59', exact=True)).to_be_visible()
            dialog.get_by_role('button', name='Cancel').click()
            page.reload()
            expect(page.get_by_role('button', name='Hide extra columns')).to_be_visible()
            expect(handle).to_have_attribute('aria-valuenow', str(int(initial) + 60))
            page.evaluate("library.display('zh')")
            expect(page.get_by_role('button', name='收起扩展列')).to_be_visible()
            expect(table.get_by_role('cell', name='hidden', exact=True)).to_have_attribute('translate', 'no')
            expect(table.get_by_role('cell', name='production', exact=True)).to_have_count(2)
            expect(table.get_by_role('cell', name='已隐藏', exact=True)).to_have_count(0)
            section = page.locator('.catalog-filters')
            if section.get_attribute('open') is None:
                section.locator('summary').click()
            input_filter = section.locator('.management-fields > div').filter(
                has=page.get_by_text('Input 类型', exact=True),
            )
            input_filter.get_by_role('button').click()
            input_filter.get_by_role('checkbox', name='hidden', exact=True).check()
            expect(table.locator('tbody tr')).to_have_count(1)
            expect(table.get_by_role('cell', name='first', exact=True)).to_be_visible()
            self.assertTrue(any('details=1' in address for address in requests))
            self.assertTrue(any('config=first' in address for address in requests))
            browser.close()

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_server_confirmation_steps_and_batch_selection(self):
        source = ROOT / 'src/api/learndl_monitor'
        html = ('<meta charset="utf-8"><p id="management-error"></p><section id="management"></section><script>'
                + (source / 'artifact_library.js').read_text()
                + "\nconst library=mountArtifactLibrary(document.body,{token:'test',managing:true,language:'zh'});"
                  "library.load()</script>")
        requests = []
        rows = [dict(host='server', external=True, module_type='nn', id=key, name='nn@gru@' + key,
                     build='build1', fingerprint=key * 32, server_archived=False, auto_status='enabled')
                for key in ('a', 'b')]

        def fixture(route: Route):
            if '/api/model-management' in route.request.url:
                route.fulfill(json={'records': rows, 'ticket_host': 'server'})
            elif '/api/action' in route.request.url:
                requests.append(route.request.post_data_json)
                route.fulfill(json={'id': requests[-1]['id']})
            else:
                route.fulfill(content_type='text/html', body=html)

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            page.route('**/*', fixture)
            page.goto('http://fixture.test/manage')
            toolbar = page.locator('.toolbar')
            dialog = page.locator('dialog')
            toolbar.get_by_text('勾选当前结果').click()
            toolbar.get_by_text('完整归档').click()
            dialog.get_by_text('核对并继续').click()
            expect(dialog.get_by_text('确认 · 完整归档')).to_be_visible()
            dialog.get_by_text('取消').click()
            toolbar.get_by_text('作废').click()
            dialog.get_by_text('核对并继续').click()
            expect(dialog.get_by_text('核对并继续')).to_be_disabled()
            dialog.locator('input').fill('invalid data')
            dialog.get_by_text('核对并继续').click()
            final = dialog.get_by_text('确认 · 作废')
            expect(final).to_be_disabled()
            self.assertFalse(requests)
            dialog.locator('input').fill('作废 2 个构建')
            final.click()
            expect(dialog).to_have_count(0)
            self.assertEqual([r['id'] for r in requests], ['a', 'a', 'b', 'b'])
            self.assertEqual(requests[-1]['confirmation'], '作废 2 个构建')
            self.assertEqual(requests[0]['fingerprint'], 'a' * 32)
            rows[0].update(retired_at='2000-01-01T00:00:00+00:00', server_archived=True)
            rows[1].update(retired_at='2099-01-01T00:00:00+00:00', server_archived=True)
            page.reload()
            expect(toolbar.get_by_text('永久删除')).to_have_count(0)
            menu = page.locator('.management-server-actions')
            expect(menu.get_by_text('永久删除')).to_have_count(1)
            menu.filter(has_text='永久删除').locator('summary').click()
            menu.get_by_text('永久删除').click()
            dialog.get_by_text('核对并继续').click()
            dialog.locator('input').fill('obsolete')
            dialog.get_by_text('核对并继续').click()
            delete = dialog.get_by_text('确认 · 永久删除')
            dialog.locator('input').fill('删除 nn@gru@a bbbbbbbb')
            expect(delete).to_be_disabled()
            dialog.locator('input').fill('删除 nn@gru@a aaaaaaaa')
            delete.click()
            expect(dialog).to_have_count(0)
            self.assertEqual(requests[-2]['operation'], 'purge')
            browser.close()
