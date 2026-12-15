"""Page registry, page-file generation, and page-header rendering.

Maintains the static lists of intro pages and dynamically discovered script
"""
from __future__ import annotations
import re
import streamlit as st
from pathlib import Path

from src.proj import Proj , Const

from src.api.interactive.ui.session_control import SC

__all__ = ['intro_pages' , 'script_pages' , 'get_page' , 'PAGE_TITLE']

PAGE_DIR = Path(__file__).parent.parent.joinpath('pages')
assert PAGE_DIR.exists() , f"Page directory {PAGE_DIR} does not exist"

INTRO_PAGES = ['home' , 'developer_info' , 'config_editor' , 'task_queue' , 'api_console']

PAGE_TITLE = f":red[:material/rocket_launch:] :rainbow[{Const.Pref.interactive.get('page_title' , 'Learndl')} (_v{Proj.version}_)]"

PAGE_ICONS = {
    'home' : ':material/home:' ,
    'developer_info' : ':material/bug_report:' ,
    'config_editor' : ':material/edit_document:' ,
    'task_queue' : ':material/event_list:' ,
    'api_console' : ':material/api:' ,
    'script_structure' : ':material/account_tree:' ,
}

INTRO_LABELS_ZH = {'home': '首页', 'developer_info': '开发者信息', 'config_editor': '配置编辑器',
                   'task_queue': '任务队列', 'api_console': 'API 控制台', 'script_structure': '脚本目录'}
INTRO_HELP_ZH = {'home': '教程、系统信息与快捷入口。', 'developer_info': '勾选要查看的开发信息。',
                 'config_editor': '编辑所选配置文件。', 'task_queue': '查看任务队列，按运行状态或来源筛选。',
                 'api_console': '浏览接口，直接运行或加入队列。', 'script_structure': '选择脚本以查看详情。'}

PAGE_HELPS = {
    'home' : f"Tutorial , System Info and Links." ,
    'developer_info' : f"This is for developer only. Check boxes to select what information to show." ,
    'config_editor' : 'This File Editor is for editing selected config files. For other config files, please use the file explorer.' ,
    'task_queue' : f"Shows the entire task queue. Adjust filter to show more specific tasks." ,
    'api_console' : 'Browse src.api endpoints with [API Interaction] (expose: true), run in-process or enqueue via the API adapter script.' ,
    'script_structure' : f"The script structure of project runs. Click the script button to switch to script page." ,
}

SCRIPT_ICONS = {
    'check'   : ':material/owl:' ,
    'autorun' : ':material/time_auto:' ,
    'data'    : ':material/database:' ,
    'factor'  : ':material/function:' ,
    'train'   : ':material/cognition:' ,
    'test'    : ':material/query_stats:' ,
    'predict' : ':material/blur_on:' ,
    'trading' : ':material/payments:',
}

def get_page(page_name : str) -> dict:
    if page_name in INTRO_PAGES:
        return _get_intro_page(page_name)
    else:
        return _get_script_page(page_name)

def intro_pages() -> dict[str, dict]:
    """Return a dict mapping intro page name → page metadata for all intro pages."""
    return {page:_get_intro_page(page) for page in INTRO_PAGES}

def script_pages(*, include_history: bool = False) -> dict[str, dict]:
    """Return run-menu pages or all script detail routes for historical reports."""
    if include_history:
        return {item.script_key: _get_script_page(item.script_key) for item in SC.path_items
                if item.is_file and item.level > 0 and item.path.suffix == '.py'}

    from src.ops.tasks.script import iter_runnable_scripts

    return {runner.script_key: _get_script_page(runner.script_key)
            for runner in iter_runnable_scripts(SC.path_items)}

def _script_detail_url_path(script_key: str) -> str:
    """Stable ``url_path`` for each script's ``st.Page`` (must be unique per script).

    Streamlit forbids ``/`` in ``url_path`` (no nested segments); use a single token.
    """
    slug = re.sub(r'[/\\]', '_', script_key)
    return f'_script_{slug}'

def _script_detail_page_callable(script_key: str):
    """Return a no-arg callable suitable for ``st.Page(..., url_path=...)``."""
    def _run() -> None:
        from src.api.interactive.ui.script_detail import show_script_detail
        show_script_detail(script_key)
    return _run

def _get_intro_page(page_name : str) -> dict:
    """Return (and cache) the metadata dict for a single intro page.

    Reuse each language’s page objects within the current Streamlit session.

    Args:
        page_name: Must be one of :data:`INTRO_PAGES`.

    Returns:
        Dict with keys ``page``, ``label``, ``head``, ``icon``, ``help``.
    """
    assert page_name in INTRO_PAGES , f"Page {page_name} not a valid intro page"
    chinese = st.session_state.get('monitor_language') == 'zh'
    cache_key = 'app_intro_pages_zh' if chinese else 'app_intro_pages_en'
    if cache_key not in st.session_state:
        st.session_state[cache_key] = {}
    if page_name not in st.session_state[cache_key]:
        label = INTRO_LABELS_ZH[page_name] if chinese else page_name.replace('_', ' ').title()
        icon = PAGE_ICONS[page_name]
        help = INTRO_HELP_ZH[page_name] if chinese else PAGE_HELPS[page_name]
        st.session_state[cache_key][page_name] = {
            'page' : st.Page(f'pages/{page_name}.py' , title = label , icon = icon , url_path = f'_intro_{page_name}') ,
            'label' : label ,
            'head' : label ,
            'icon' : icon ,
            'help' : help ,
        }
    return st.session_state[cache_key][page_name]

def _get_script_page(script_key: str) -> dict:
    """Return (and cache) the metadata dict for a script page.

    Creates a ``st.Page`` wrapping :func:`~src.api.interactive.ui.script_detail.show_script_detail`
    and stores the result in ``st.session_state['app_script_pages']``.

    Args:
        script_key: Relative path key such as ``'4_train/1_train_model.py'``.

    Returns:
        Dict with keys ``page``, ``group``, ``label``, ``head``, ``icon``,
        ``help``, ``runner``.
    """
    runner = SC.get_script_runner(script_key)
    if 'app_script_pages' not in st.session_state: 
        st.session_state['app_script_pages'] = {}
    
    cached = st.session_state['app_script_pages'].get(runner.script_key)
    if cached is None or cached.get('runner') is not runner:

        icon = SCRIPT_ICONS.get(runner.script_group, ':material/description:')
        help = f"**Script**: *{str(runner.script)}*\n**Description**: {runner.content}"
        if runner.todo: 
            help += f"\n**TODO**: {runner.todo}"
        st.session_state['app_script_pages'][runner.script_key] = {
            'page' : st.Page(
                _script_detail_page_callable(runner.script_key),
                title = runner.format_path,
                icon = icon,
                url_path = _script_detail_url_path(runner.script_key),
                visibility = "visible" if runner.pipeline_runnable else "hidden",
            ),
            'group' : runner.script_group ,
            'label' : runner.format_path ,
            'head' : runner.format_path ,
            'icon' : icon ,
            'help' : help ,
            'runner' : runner ,
        }
    return st.session_state['app_script_pages'][runner.script_key]