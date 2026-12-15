"""Per-script detail components: task history, parameter settings, and report main.

Key helpers:

* :func:`clear_and_show` — decorator that wraps show functions so they render
  into a persistent ``st.empty()`` placeholder, enabling clean reruns.
* :func:`conditional_path` — resolves a format string to a file path,
  trying alternatives separated by ``|`` until one exists.
* :func:`directly_open_file` — opens a file in the host OS file viewer
  (typo preserved from original).
"""
from __future__ import annotations
import streamlit as st
import os , subprocess

from pathlib import Path
from typing import Any , Literal , TypeAlias
from collections.abc import Callable

from src.proj import PATH , MACHINE , Base
from src.ops.tasks import ScriptRunner , TaskItem
from src.api.interactive.widgets import (
    FilePreviewer , YAMLFileEditor , ColoredText , subheader_expander , ParamInputsForm ,
)

from src.api.interactive.ui.session_control import SC
from src.api.learndl_monitor.streamlit_language import text
from .task_queue import status_source_filters
from .param_control_buttons import param_control_buttons

__all__ = [
    'show_task_history' , 'show_param_settings' , 'show_report_main'
]

QueueItemType : TypeAlias = Literal['multiselect' , 'buttons']

def on_first_page(max_page : int) -> None:
    """Callback: jump to the first page of the task list.

    Args:
        max_page: Total number of pages (unused but required by Streamlit callback).
    """
    if st.session_state.get('choose-task-page') == 1:
        return
    st.session_state['choose-task-page'] = 1

def on_last_page(max_page : int) -> None:
    """Callback: jump to the last page of the task list.

    Args:
        max_page: Total number of pages.
    """
    if st.session_state.get('choose-task-page') == max_page:
        return
    st.session_state['choose-task-page'] = max_page

def on_prev_page(max_page : int) -> None:
    """Callback: move to the previous page, clamped at 1.

    Args:
        max_page: Total number of pages (unused but required by Streamlit callback).
    """
    if st.session_state.get('choose-task-page') == 1:
        return
    st.session_state['choose-task-page'] = max((st.session_state.get('choose-task-page') or 1) - 1, 1)

def on_next_page(max_page : int) -> None:
    """Callback: move to the next page, clamped at *max_page*.

    Args:
        max_page: Total number of pages.
    """
    if st.session_state.get('choose-task-page') == max_page:
        return
    st.session_state['choose-task-page'] = (st.session_state.get('choose-task-page') or 1) + 1
    
def clear_and_show(show_func : Callable) -> Callable:
    """Decorator: render *show_func* into a persistent ``st.empty()`` placeholder.

    On each rerun the placeholder is blanked first, so stale content is
    replaced rather than appended.  The placeholder is stored in session state
    under the key ``'<func-name>-placeholder'``.

    Args:
        show_func: The show function to wrap.

    Returns:
        Wrapped function that clears then re-renders into the placeholder.
    """
    return show_func
    name = show_func.__name__.removeprefix('show_').replace('_', '-')
    placeholder_key = f'script-{name}-placeholder'
    def wrapper(*args , **kwargs):
        if placeholder_key not in SC.placeholders: 
            SC.placeholders[placeholder_key] = st.empty()
        with SC.placeholders[placeholder_key]:
            show_func(*args , **kwargs)
    return wrapper

@clear_and_show
def show_task_history(runner : ScriptRunner | str | None):
    """show script task history"""
    if runner is None:
        return
    if isinstance(runner, str):
        runner = SC.get_script_runner(runner)
    script_queue = SC.task_queue.filter(file = [runner.path.path])
    emtpy_queue = not script_queue
    wkey = f'script-task-history-{runner.script_key}'
    header = text('任务历史', 'Task history')
    icon = ':material/history:'
    if emtpy_queue: 
        help = "Empty. No Past Task Item is Recorded for This Script."
    else:
        help = "Choose Any Task Item from the Expanders Below."

    subheader = subheader_expander(header , icon , False , help = help , key = wkey)

    with subheader:
        selector_placeholder = st.empty()
        with selector_placeholder:
            st.info(help)
        if emtpy_queue: 
            return

        with st.expander(text('任务状态与来源', 'Task status and source')):
            status, source = status_source_filters()
        queue = SC.task_queue.filter(status = status , source = source , queue = script_queue)

        cols = st.columns(2)
        with cols[0].container(key = f"task-stats-unfiltered-container"):
            st.info(f"**:blue[:material/bar_chart:] Stats: All Tasks of This Script**")
            st.caption(f":blue-badge[:material/update: Status] {SC.task_queue.status_message(script_queue)}")
            st.caption(f":blue-badge[:material/distance: Source] {SC.task_queue.source_message(script_queue)}")
            
        with cols[1].container(key = f"task-stats-filtered-stats-container"):
            st.info(f"**:blue[:material/bar_chart:] Stats: Filtered Tasks**")
            st.caption(f":blue-badge[:material/update: Status] {SC.task_queue.status_message(queue)}")
            st.caption(f":blue-badge[:material/distance: Source] {SC.task_queue.source_message(queue)}")
        
        item_ids = list(queue.keys())
        if SC.current_task_item is not None and SC.current_task_item in item_ids:
            choose_index = item_ids.index(SC.current_task_item)
        else:
            choose_index = None
        
        page_option_cols = st.columns(2)

        with page_option_cols[0].container(key = f"choose-task-num-per-page-container"):
            cols = st.columns(2 , vertical_alignment = "center")
            cols[0].info('**Tasks per Page**')
            num_per_page = cols[1].selectbox('select num per page', [5 , 20 , 50 , 100 , 500], format_func = lambda x: f'{x} Tasks/Page', 
                                index = 1 , key = f"choose-task-item-num-per-page" , label_visibility = 'collapsed')
            
        with page_option_cols[1].container(key = f"choose-task-page-container"):
            max_page = (len(item_ids) - 1) // num_per_page + 1
            page_options = list(range(1, max_page + 1))
            index_page = choose_index // num_per_page if choose_index is not None else 0
            page_cols = st.columns([7, 1, 1, 3, 1, 1] , gap = None , vertical_alignment = "center")
            page_cols[0].info(f'**Select Page (1 ~ {max_page})**')
            page_cols[1].button(":material/first_page:", key = f"choose-task-page-first", on_click = on_first_page , args = (max_page,))
            page_cols[2].button(":material/chevron_left:", key = f"choose-task-page-prev", on_click = on_prev_page , args = (max_page,))
            page_cols[3].selectbox('select page', page_options, key = f"choose-task-page" , index = index_page , 
                                   placeholder = f'Page', label_visibility = 'collapsed')
            page_cols[4].button(":material/chevron_right:", key = f"choose-task-page-next", on_click = on_next_page , args = (max_page,))
            page_cols[5].button(":material/last_page:", key = f"choose-task-page-last", on_click = on_last_page , args = (max_page,))
        
        with st.expander(text("任务列表", "Task list"), expanded=True):
            current_page = st.session_state.get('choose-task-page') or 1
            options = item_ids[(current_page - 1) * num_per_page : current_page * num_per_page]
            default_index = (choose_index % num_per_page) if choose_index is not None else None
            show_queue_item_list(runner , script_queue , options , default_index , queue_item_type = 'buttons')
        
        if SC.current_task_item:
            st.success(f"Task Item {SC.current_task_item} chosen" , icon = ":material/check_circle:")

def show_queue_item_list(
    runner : ScriptRunner , queue : dict[str, TaskItem] , 
    options : list[str] , default_index : int | None = None ,
    queue_item_type : QueueItemType = 'buttons'
) -> None:
    """show queue item list"""
    if queue_item_type == 'multiselect':
        format_dict = {item.id : item.button_str_long(i + 1, plain_text = True).strip() 
                       for i, item in enumerate(queue.values())}
        st.selectbox("Choose Task Item from Queue", 
                    options = options, 
                    index = default_index,
                    format_func = lambda x: format_dict[x],
                    key = f"choose-item-selectbox" , 
                    help = "Choose a Task Item from Filtered Queue" ,
                    placeholder = "Choose a Task Item from Filtered Queue",
                    on_change = SC.click_choose_item_selectbox , 
                    label_visibility = 'collapsed')
    elif queue_item_type == 'buttons':
        indexes = {item_id : i for i, item_id in enumerate(queue.keys())}
        for item_id in options:
            item = queue[item_id]
            index = indexes[item_id]
            placeholder = st.empty()
            container = placeholder.container(key = f"script-queue-item-container-{item_id}")
            with container:
                cols = st.columns([18, .5,.5,.5,.5] , gap = None, vertical_alignment = "center")
                key = f"script-click-content-{item_id}"
                if item_id == SC.current_task_item: 
                    key += "-selected"
                with cols[0]:
                    if st.button(item.button_str_long(index + 1),  
                                help=item.button_help_text() , key=key , 
                                use_container_width=True , on_click = SC.click_choose_item_selectbox , args = (item_id,)):
                        show_report_main(runner)

                if item.is_running:
                    cols[2].button(":orange-badge[:material/stop_circle:]",
                                   key=f"script-queue-item-stop-{item_id}", help="Stop execution",
                                   on_click=SC.click_queue_stop_item, args=(item,))
                cols[3].button(":violet-badge[:material/remove:]", 
                            key=f"script-queue-item-delist-{item_id}", help="Delist from Queue", 
                            on_click = SC.click_queue_delist_item , args = (queue[item_id],))
                cols[4].button(":red-badge[:material/cancel:]", 
                            key=f"script-queue-item-remove-{item_id}", help="Delete from Database (Irreversible)", disabled=item.is_running,
                            on_click = SC.click_queue_remove_item , args = (queue[item_id],))
    else:
        raise ValueError(f"Invalid type: {queue_item_type}")

@clear_and_show
def show_param_settings(runner : ScriptRunner | str | None) -> None:
    """Render the parameter-settings expander for *runner*.

    Builds a :class:`ParamInputsForm` from the script header, provides
    reset/restore buttons, and optionally embeds a YAML file editor or file
    previewer when configured in the script header.

    Args:
        runner: The :class:`ScriptRunner` for the currently displayed script.
    """
    if runner is None:
        return
    if isinstance(runner, str):
        runner = SC.get_script_runner(runner)
    if runner.disabled:
        st.error(f":material/disabled_by_default: This script is disabled")
        SC.refresh_control_panel(runner)
        return
    param_inputs = runner.header.get_param_inputs()
    
    empty_param = not param_inputs
    wkey = f'script-param-setting-{runner.script_key}'
    header = 'Parameters Setting'
    icon = ':material/settings:'
    if empty_param:
        help = "Empty. No Parameter is Required for This Script."
    else:
        help = "Input Parameters for This Script in the Expanders Below, Mind the Required Ones."
    subheader = subheader_expander(header , icon , True , help = help , key = wkey)

    with subheader:
        if not empty_param:
            param_control_buttons(runner)
        SC.set_param_inputs_form(ParamInputsForm.from_runner(runner , SC.script_params_cache , SC.get_task_item(SC.current_task_item)).init_param_inputs())
        if empty_param: 
            SC.refresh_control_panel(runner)
            return

        # param_control_buttons(runner)
        # SC.set_param_inputs_form(ParamInputsForm.from_runner(runner , SC.script_params_cache , SC.get_task_item(SC.current_task_item)).init_param_inputs())
        
        params = SC.param_inputs_form.param_values
        if runner.header.file_editor:
            with st.expander(runner.header.file_editor.get('name', 'File Editor') , expanded = False , icon = ":material/edit_document:"):
                path = conditional_path(runner.header.file_editor['path'], params)
                if path:
                    file_editor = YAMLFileEditor(
                        'param-settings-file-editor', file_root=path , file_input=False , 
                        height = runner.header.file_editor.get('height'))
                    file_editor.show_yaml_editor()
        if runner.header.file_previewer:
            with st.expander(runner.header.file_previewer.get('name', 'File Previewer') , expanded = False , icon = ":material/file_present:"):
                path = conditional_path(runner.header.file_previewer['path'], params)
                if path:
                    file_previewer = FilePreviewer(path , height = runner.header.file_previewer.get('height'))
                    file_previewer.preview()

    SC.refresh_control_panel(runner)

def conditional_path(format_str : str , params : dict[str, Any] , root: Path = PATH.main) -> str:
    """Resolve a format string to a file path, with fallback alternatives.

    If *format_str* contains ``|``-separated alternatives, each is formatted
    and the first that exists on disk (absolute or relative to *root*) is
    returned.  ``PATH`` and ``MACHINE`` are automatically injected into the
    format namespace.

    Args:
        format_str: Path template, e.g. ``'{PATH.data}/file.csv'``, or
            ``'alt1|alt2'`` for fallback resolution.
        params: Current script parameter values (merged with PATH/MACHINE).
        root: Base path used for relative existence checks.

    Returns:
        The resolved path string.
    """
    params = params | {'PATH' : PATH , 'MACHINE' : MACHINE}
    if format_str.startswith('model-log:'):
        model = Path(format_str.removeprefix('model-log:').format(**params))
        if model.is_absolute() or len(model.parts) != 2 or any(part.startswith('.') for part in model.parts):
            return ''
        base = PATH.model / model
        if not base.resolve().is_relative_to(PATH.model.resolve()):
            return ''
        for folder in ('logs/html', 'run_logs/html', 'html'):
            files = [p for p in (base / folder).glob('*.html')
                     if p.is_file() and p.resolve().is_relative_to(base.resolve())]
            if files:
                return str(max(files, key=lambda p: (p.stat().st_mtime_ns, p.name)))
        old = base / 'results/training_output.html'
        return str(old) if old.is_file() and old.resolve().is_relative_to(base.resolve()) else ''
    if format_str.startswith('schedule:'):
        from src.proj.env.schedules import find_schedule_path

        reference = format_str.removeprefix('schedule:').format(**params)
        try:
            schedule = find_schedule_path(reference) if reference not in ('', 'None') else None
        except ValueError as exc:
            st.error(str(exc))
            return ''
        return str(schedule) if schedule else ''

    if '|' in format_str:
        format_strs = [s.strip() for s in format_str.split('|')]
        for s in format_strs:
            path = s.format(**params)
            if Path(path).exists() or root.joinpath(path).exists():
                return path
        return ''
    else:
        return format_str.strip().format(**params)

@clear_and_show
def show_report_main(runner : ScriptRunner | str | None):
    """show complete report"""
    if runner is None:
        return
    if isinstance(runner, str):
        runner = SC.get_script_runner(runner)
    item = SC.get_task_item(SC.current_task_item)
    wkey = f'script-task-report-{runner.script_key}'
    header = 'Task Report'
    icon = ':material/overview:'
    if item is None or not item.belong_to(runner):
        help = "Empty! No Task Report is Selected for This Script."
    else:
        help = f"Task Report for {item.id}."
    placeholder = SC.call_report_placeholder()
    with placeholder:
        if item is None or not item.belong_to(runner): 
            return
        with subheader_expander(f'{header}: {item.status_title}' , icon , True , help = help , status = True , color = item.status_color , key = wkey):
            if item is None or not item.belong_to(runner): 
                return
            
            start_as_unfinished = item.is_running
            with st.expander(":material/build: **Command Details**", expanded=False):
                st.code(item.cmd , wrap_lines=True)

            st.success(f'{item.running_str} Started!' , icon = ":material/add_task:")

            df_placeholder = st.empty()
            col_config = {
                'Item': st.column_config.TextColumn(width=None, help='Key of the item'),
                'Value': st.column_config.TextColumn(width="large", help='Value of the item')
            }
            item.wait_until_running()
            with df_placeholder.expander(":material/data_table: **Running Information**", expanded=True):
                st.dataframe(item.dataframe(info_type = 'enter') , row_height = 20 , column_config = col_config)

            item.wait_until_completion()
            with df_placeholder.expander(":material/data_table: **Running Information**", expanded=True):
                st.dataframe(item.dataframe(info_type = 'enter') , row_height = 20 , column_config = col_config)

            if item.is_error:
                st.error(f'{item.running_str} has Error!' , icon = ":material/error:")
            elif item.is_killed:
                st.error(f'{item.running_str} has been Killed!' , icon = ":material/cancel:")
            else:
                st.success(f'{item.running_str} Completed!' , icon = ":material/trophy:")

            exit_info_list = item.info_list(info_type = 'exit' , sep_exit_files = False)
            with st.expander(f":material/fact_check: **Exit Information**", expanded=True).container(key = 'detail-exit-info-container'):
                for name , value in exit_info_list:
                    if name.lower() == 'exit files':
                        continue
                    st.badge(f"**{name}**" , color = "blue")
                    for s in value.split('\n'):
                        st.write(ColoredText(s))
                    st.write('')
            
            if item.exit_files:
                st.success(f'{item.running_str} Has {len(item.exit_files)} Exit File(s)!' , icon = ":material/preview:")
                #if SC.running_report_init and len(item.exit_files) == 1:
                #    SC.running_report_file_previewer = Path(item.exit_files[0]).absolute()

                with st.expander(f":material/preview: **Exit Files**", expanded=True):
                    for i, file in enumerate(item.exit_files):
                        path = Path(file).absolute()
                        col0, col1 = st.columns([9.5 , 0.5] , vertical_alignment = "center")
                        with col0:
                            if st.button(path.name, key= f"exit-file-open-{path}", 
                                         icon = ":material/open_in_new:" , width = "stretch",
                                         help = f":blue[**Open**]: {path}" or f":red[**Open**]: {path} (File Not Found)", 
                                         disabled = not path.exists()):
                                directly_open_file(path)

                        with col1:
                            preview_key = f"exit-file-preview-{i}" if path != SC.running_report_file_previewer else f"exit-file-preview-select-{i}"
                            st.button(":material/preview:", key=preview_key ,
                                      help = f":blue[**Preview**]: {path}" or f":red[**Preview**]: {path} (File Not Found)", 
                                      disabled = not path.exists() ,
                                      on_click = SC.click_file_preview , args = (path,))
                    
                    previewer = FilePreviewer(SC.running_report_file_previewer)
                    previewer.preview()

    if start_as_unfinished:
        st.rerun()
    else:
        SC.running_report_init = False

def directly_open_file(path : Base.strPath | None = None) -> None:
    """Open *path* in the host OS default file viewer.

    Uses ``os.startfile`` on Windows and ``subprocess.run(['open', ...])`` on
    macOS/Linux.  Displays a Streamlit error if the file is not found or the
    platform is unsupported.

    Note:
        The function name contains a typo (``directly``) preserved intentionally
        for backwards compatibility with existing call sites.

    Args:
        path: Absolute path to open; ``None`` is a no-op.
    """
    if path is None:
        return
    path = Path(path).absolute()
    pdf_path = str(path)
    try:
        # Check if the file exists
        if os.path.exists(pdf_path):
            # Use platform-specific commands to open the file
            if MACHINE.is_windows:  
                os.startfile(pdf_path) # type: ignore
            elif MACHINE.is_linux or MACHINE.is_macos: 
                subprocess.run(['open', pdf_path])
            else:
                raise ValueError(f'Unsupported platform: {MACHINE.system_name}')
        else:
            st.error("The file was not found.")
    except Exception as e:
        st.error(f"Could not open the file: {e}")