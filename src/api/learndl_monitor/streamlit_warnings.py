"""Streamlit-specific warning panel that paints after the initial page run."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from streamlit.components.v2 import component

from .access import is_guest
from .restart_control import console_port
from .warnings import common_warnings

__all__ = ['show_warnings']

_ASSETS = Path(__file__).parent
_STREAMLIT_ADAPTER = """
export default function({data, parentElement}) {
  const root = parentElement.querySelector('.streamlit-warning-view');
  // Streamlit may replace the component DOM when fragment data changes.
  // Keep interaction state for this browser page, including a dismissed set.
  const key = Symbol.for('learndl.streamlit.warningBar');
  const state = window[key] ??= MonitorWarningBar.initialState();
  const bar = root.warningBar ??= new MonitorWarningBar(root, state);
  bar.transport = data.service && location.hostname === '127.0.0.1' ? upgradeTransport(data.service) : null;
  if (state.reset !== data.reset) {
    state.reset = data.reset;
    bar.reopen();
  }
  bar.update(data.warnings, data.lang);
  bar.start();
}
"""


@st.cache_resource
def _component():
    return component(
        'learndl_warning_bar',
        html='<div class="streamlit-warning-view" hidden></div>',
        css=(_ASSETS / 'streamlit_warnings.css').read_text(encoding='utf-8'),
        js=(_ASSETS / 'warning_bar.js').read_text(encoding='utf-8') + _STREAMLIT_ADAPTER,
    )


@st.fragment(run_every=2)
def _render(lang, reset, service):
    if not st.session_state.get('monitor_warning_page_entered'):
        st.session_state['monitor_warning_page_entered'] = True
        st.empty()
        return
    warnings = common_warnings()
    if warnings is not None:
        origin = None if not service or is_guest(st.context.headers) else {
            'service': service, 'pid': os.getpid(), 'consolePort': console_port(),
        }
        _component()(key='monitor-warning-bar', data={'warnings': warnings, 'lang': lang, 'reset': reset, 'service': origin})
    else:
        st.empty()


def show_warnings(*, refresh=False, service=None):
    if refresh:
        st.session_state['monitor_warning_reset'] = st.session_state.get('monitor_warning_reset', 0) + 1
    _render(st.session_state.get('monitor_language', 'en'), st.session_state.get('monitor_warning_reset', 0), service)
