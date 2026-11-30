"""Bottom resize handle for the Streamlit workbench's script list."""
from __future__ import annotations

from pathlib import Path

import streamlit as st
from streamlit.components.v2 import component

from .streamlit_language import text

__all__ = ['show_script_list_resize']

_ADAPTER = """
export default function({data, parentElement}) {
  const handle = parentElement.querySelector('.script-list-height');
  const panel = document.querySelector('.st-key-sidebar-script-links');
  if (!panel) return;
  panel.id = 'research-script-list';
  panel.style.overflowY = 'auto';
  panel.style.height = 'var(--sidebar-list-height, auto)';
  panel.style.maxHeight = 'var(--sidebar-list-height, min(62dvh, 540px))';
  handle.setAttribute('aria-label', data.label);
  handle.title = data.label;
  const sidebar = panel.closest('[data-testid="stSidebar"]');
  function labelToggle() {
    const open = sidebar.getAttribute('aria-expanded') === 'true';
    const button = open ? sidebar.querySelector('[data-testid="stSidebarCollapseButton"] button')
                        : document.querySelector('[data-testid="stExpandSidebarButton"]');
    if (!button) return;
    button.title = open ? data.collapse : data.expand;
    button.setAttribute('aria-label', button.title);
    button.setAttribute('aria-expanded', String(open));
  }
  const observer = new MutationObserver(labelToggle);
  observer.observe(sidebar, {attributes:true, attributeFilter:['aria-expanded']});
  labelToggle();
  const unbind = bindPanelResize(handle, panel, {
    axis:'y', property:'--sidebar-list-height', key:'learndl-research-script-list-height',
    min:72, max:() => Math.max(72, Math.floor(innerHeight * .78)),
  });
  return () => { observer.disconnect(); unbind(); };
}
"""


@st.cache_resource
def _component():
    resize = Path(__file__).with_name('panel_resize.js').read_text(encoding='utf-8')
    return component(
        'learndl_script_list_resize',
        html='<div class="script-list-height"></div>',
        css="""
        .script-list-height { display:grid; place-items:center; height:18px; cursor:row-resize; touch-action:none; }
        .script-list-height::before { content:""; width:44px; height:3px; border-radius:3px; background:#73869c; }
        .script-list-height:is(:hover,:focus-visible,.dragging)::before { background:#55ccb9; }
        """,
        js=resize + _ADAPTER,
    )


def show_script_list_resize():
    st.html("""
        <style>
        [data-testid="stSidebarCollapseButton"] { visibility:visible; opacity:1; }
        :is([data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"]) {
            width:28px; height:30px; background:#202c3a; color:#e2e8f0;
            border:1px solid #3b4b60; border-radius:6px;
        }
        :is([data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"]):is(:hover,:focus-visible) {
            border-color:#55ccb9;
        }
        :is([data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"]) > span { display:none; }
        [data-testid="stSidebarCollapseButton"] button::before { content:"‹"; font:22px/1 sans-serif; }
        [data-testid="stExpandSidebarButton"]::before { content:"›"; font:22px/1 sans-serif; }
        </style>
    """)
    _component()(key='monitor-script-list-height', data={
        'label': text('调整脚本列表高度', 'Resize script list height'),
        'collapse': text('收起脚本列表', 'Collapse script list'),
        'expand': text('展开脚本列表', 'Expand script list'),
    })
