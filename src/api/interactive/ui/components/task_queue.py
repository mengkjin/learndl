"""Task queue page: full task list with filter controls, pagination, and inline reports."""
from __future__ import annotations
import streamlit as st
from typing import Literal , TypeAlias
from collections.abc import Callable

from src.proj import PATH
from src.api.learndl_monitor.streamlit_language import text

from src.api.interactive.ui.session_control import SC

__all__ = ['show_task_queue']

QueueType : TypeAlias = Literal['full' , 'filter' , 'latest']

def on_first_page(max_page : int) -> None:
    """Callback: jump to page 1 of the task queue list."""
    if st.session_state.get('choose-task-page') == 1:
        return
    st.session_state['choose-task-page'] = 1

def on_last_page(max_page : int) -> None:
    """Callback: jump to the last page of the task queue list."""
    if st.session_state.get('choose-task-page') == max_page:
        return
    st.session_state['choose-task-page'] = max_page

def on_prev_page(max_page : int) -> None:
    """Callback: move to the previous page, clamped at 1."""
    if st.session_state.get('choose-task-page') == 1:
        return
    st.session_state['choose-task-page'] = max((st.session_state.get('choose-task-page') or 1) - 1, 1)

def on_next_page(max_page : int) -> None:
    """Callback: move to the next page, clamped at *max_page*."""
    if st.session_state.get('choose-task-page') == max_page:
        return
    st.session_state['choose-task-page'] = (st.session_state.get('choose-task-page') or 1) + 1

def show_task_queue(queue_type : QueueType = 'filter') -> None:
    """Render the complete task-queue page content.

    Args:
        queue_type: ``'full'`` shows all tasks in a fixed-height container;
            ``'filter'`` applies the sidebar filter widgets; ``'latest'``
            shows the N most recent tasks.
    """
    with st.container(key="task-queue-container"):
        show_queue_header()
        if queue_type == 'filter': 
            show_task_filters()
        with st.expander(text('任务列表', 'Task list'), expanded=True):
            show_queue_item_list(queue_type)

def show_task_queue_header_button(name : str, click_on : Callable, icon : str, help : str , title : str) -> None:
    """Render a single icon-button with a small capitalised label below it.

    Args:
        name: Unique suffix appended to the Streamlit widget key.
        click_on: Callback invoked when the button is clicked.
        icon: Material icon string for the button face.
        help: Tooltip text shown on hover.
        title: Short label displayed beneath the button.
    """
    with st.container():
        st.button(icon, key=f"task-queue-{name}",  help = help , on_click=click_on)
        body = f"""
        <div style="
            margin-bottom: 0px;
            margin-top: -10px;
            padding: 0 0 20px 0;
            font-size: 12px;
            font-weight: 600;
            white-space: nowrap;
            text-align: center;
            align-self: center;
        ">{title.title()}</div>
        """       
        st.markdown(body , unsafe_allow_html = True)

def show_queue_header() -> None:
    """Render the action buttons row and the last-action status banner."""
    with st.container(key = "queue-header-buttons"):
        buttons = {
            'sync' : {
                'call' : SC.click_queue_sync , 
                'icon' : ":material/directory_sync:" ,
                'help' : text("将历史任务同步到当前队列", "Sync Historical Tasks into Current Queue") ,
                'title' : text("同步队列", "Sync Queue") ,
            } ,
            'refresh' : {
                'call' : SC.click_queue_refresh , 
                'icon' : ":material/refresh:" ,
                'help' : text("刷新队列", "Refresh Queue") ,
                'title' : text("刷新队列", "Refresh Queue") ,
            } ,
            'clean' : {
                'call' : SC.click_queue_clean , 
                'icon' : ":material/mop:" ,
                'help' : text("删除所有出错任务（不可撤销）", "Remove All Error Tasks (Irreversible)") ,
                'title' : text("删除出错任务", "Remove Errors") ,
            } ,
            'delist-all' : {
                'call' : SC.click_queue_delist_all , 
                'icon' : ":material/clear_all:" ,
                'help' : text("将所有任务移出队列", "Delist All Tasks in Queue") ,
                'title' : text("全部移出队列", "Delist All") ,
            } ,
            'remove-all' : {
                'call' : SC.click_queue_remove_all , 
                'icon' : ":material/delete_history:" ,
                'help' : text("备份并删除全部任务", "Backup and Remove All") ,
                'title' : text("备份并删除全部任务", "Remove/Backup All") ,
            } ,
            'restore-all' : {
                'call' : SC.click_queue_restore_all , 
                'icon' : ":material/restore:" ,
                'help' : text("从备份恢复", "Restore from Backup") ,
                'title' : text("恢复备份", "Restore Backup") ,
            } ,
        }
        cols = st.columns(len(buttons) + 2 , gap = "small" , vertical_alignment = "center")
        for col , (name , but) in zip(cols[1:-1] , buttons.items()):
            with col:
                show_task_queue_header_button(name , but['call'] , but['icon'] , but['help'] , but['title'])
            
    if SC.queue_last_action:
        if SC.queue_last_action[1]:
            st.success(SC.queue_last_action[0] , icon = ":material/check_circle:")
        else:
            st.error(SC.queue_last_action[0] , icon = ":material/error:")
        
    if SC.task_queue.empty:
        st.warning(text("队列为空。运行脚本后可在此查看任务。", "Queue is empty, click the script below to run and it will be displayed here") , icon = ":material/queue_play_next:")
        return

    st.caption(f":blue[:material/bar_chart:] {SC.task_queue.status_message()}")
    st.caption(f":blue[:material/bar_chart:] {SC.task_queue.source_message()}")
        
def status_source_filters(on_status=None, on_source=None):
    labels = {"All": "全部", "Running": "运行中", "Complete": "完成", "Error": "错误", "Other": "其他"}
    def caption(value):
        return text(labels.get(value, value), value)
    status = st.radio(text("运行状态", "Running status"), ["All", "Running", "Complete", "Error"],
                      format_func=caption, key="task-filter-status", horizontal=True, on_change=on_status)
    source = st.radio(text("脚本来源", "Script source"), ["All", "Py", "App", "Bash", "Other"],
                      format_func=caption, key="task-filter-source", horizontal=True, on_change=on_source)
    return status, source


def show_task_filters() -> None:
    """Render the task-filter expander (status, source, folder, file multi-selects)."""
    with st.container(key="task-filter-container").expander(
        text("任务状态、来源与脚本", "Task status, source and script"), icon=":material/filter_list:"
    ):
        status_source_filters(SC.change_queue_filter_status, SC.change_queue_filter_source)
        folder_options = [item.path for item in SC.path_items if item.is_dir]
        file_options = [item.path for item in SC.path_items if item.is_file]
        st.multiselect(text(":blue-badge[**脚本文件夹**]", ":blue-badge[**Script Folder**]") , folder_options , key = "task-filter-path-folder" ,
                        format_func = lambda x: str(x.relative_to(PATH.scpt)) ,
                        on_change = SC.change_queue_filter_path_folder)
        st.multiselect(text(":blue-badge[**脚本文件**]", ":blue-badge[**Script File**]") , file_options , key = "task-filter-path-file" ,
                        format_func = lambda x: x.name ,
                        on_change = SC.change_queue_filter_path_file)    
        
def show_queue_item_list(queue_type : QueueType = 'filter') -> None:
    """Render the paginated task-item list with per-item action buttons.

    Args:
        queue_type: Determines which slice of the queue is displayed — same
            semantics as :func:`show_task_queue`.
    """
    if queue_type == 'full':
        queue = SC.task_queue.queue
        container_height = 500
    elif queue_type == 'filter':
        queue = SC.get_filtered_queue()
        container_height = 'content'
    elif queue_type == 'latest':
        queue = SC.get_latest_queue()
        container_height = 'content'
        st.info(f"Showing latest {len(queue)} tasks" , icon = ":material/info:")
    else:
        raise ValueError(f"Invalid queue type: {queue_type}")
    cols = st.columns(2)
    with cols[0].container(key = f"task-stats-unfiltered-container"):
        st.info(f"**:blue[:material/bar_chart:] Stats: All Tasks**")
        st.caption(f":blue-badge[:material/update: Status] {SC.task_queue.status_message()}")
        st.caption(f":blue-badge[:material/distance: Source] {SC.task_queue.source_message()}")
        
    with cols[1].container(key = f"task-stats-filtered-stats-container"):
        st.info(f"**:blue[:material/bar_chart:] Stats: Filtered Tasks**")
        st.caption(f":blue-badge[:material/update: Status] {SC.task_queue.status_message(queue)}")
        st.caption(f":blue-badge[:material/distance: Source] {SC.task_queue.source_message(queue)}")

    item_ids = list(queue.keys())
    if SC.running_report_queue is not None and SC.running_report_queue in item_ids:
        choose_index = item_ids.index(SC.running_report_queue)
    else:
        choose_index = None

    page_option_cols = st.columns(2)

    with page_option_cols[0].container(key = f"choose-task-num-per-page-container"):
        cols = st.columns(2 , vertical_alignment = "center" , gap = None)
        cols[0].info('**Tasks per Page**')
        num_per_page = cols[1].selectbox('select num per page', [5 , 20 , 50 , 100 , 500], format_func = lambda x: f'{x} Tasks/Page', 
                            index = 1 , key = f"choose-task-item-num-per-page" , label_visibility = 'collapsed')
        
    with page_option_cols[1].container(key = f"choose-task-page-container"):
        max_page = (len(item_ids) - 1) // num_per_page + 1
        page_options = list(range(1, max_page + 1))
        index_page = choose_index // num_per_page if choose_index is not None else 0
        page_cols = st.columns([7, 1, 1, 3, 1, 1] , vertical_alignment = "center" , gap = None)
        page_cols[0].info(f'**Select Page (1 ~ {max_page})**')
        page_cols[1].button(":material/first_page:", key = f"choose-task-page-first", on_click = on_first_page , args = (max_page,))
        page_cols[2].button(":material/chevron_left:", key = f"choose-task-page-prev", on_click = on_prev_page , args = (max_page,))
        page_cols[3].selectbox('select page', page_options, key = f"choose-task-page" , index = index_page , 
                                placeholder = f'Page', label_visibility = 'collapsed')
        page_cols[4].button(":material/chevron_right:", key = f"choose-task-page-next", on_click = on_next_page , args = (max_page,))
        page_cols[5].button(":material/last_page:", key = f"choose-task-page-last", on_click = on_last_page , args = (max_page,))
        
    with st.container(height = container_height , key = f"queue-item-list-container"):
        current_page = st.session_state.get('choose-task-page') or 1
        item_options = item_ids[(current_page - 1) * num_per_page : current_page * num_per_page]
        
        for i , item_id in enumerate(item_options):
            item = queue[item_id]
            index = (current_page - 1) * num_per_page + i + 1
            placeholder = st.empty()
            container = placeholder.container(key = f"queue-item-container-{item.id}")
            with container:
                cols = st.columns([18, .5,.5,.5,.5] , gap = None , vertical_alignment = "center")
                cols[0].button(item.button_str_long(index),  help=item.button_help_text() , key=f"click-content-{item.id}" , 
                               use_container_width=True , on_click = SC.click_queue_item , args = (item,))
                if cols[1].button(
                    ":blue-badge[:material/slideshow:]", 
                    key=f"queue-item-report-{item.id}" ,
                    help = "Show complete report in main page" ,
                    on_click = SC.click_show_complete_report , args = (item,)):
                    meta = SC.get_page(item.script_key)
                    if meta:
                        st.switch_page(meta['page'])
                    
                if item.is_running:
                    cols[2].button(":orange-badge[:material/stop_circle:]",
                                   key=f"queue-item-stop-{item.id}", help="Stop execution",
                                   on_click=SC.click_queue_stop_item, args=(item,))
                cols[3].button(":violet-badge[:material/remove:]", 
                            key=f"queue-item-delist-{item.id}", help="Delist from Queue", 
                            on_click = SC.click_queue_delist_item , args = (item,))
                cols[4].button(":red-badge[:material/cancel:]", 
                            key=f"queue-item-remove-{item.id}", help="Delete from Database (Irreversible)", disabled=item.is_running,
                            on_click = SC.click_queue_remove_item , args = (item,))
                
                if SC.running_report_queue is None or SC.running_report_queue != item.id:
                    continue
            
                status_text = f'Running Report {item.status_state.title()}'
                status = st.status(status_text , state = item.status_state , expanded = True)

                with status:
                    col_config = {
                        'Item': st.column_config.TextColumn(width=None, help='Key of the item'),
                        'Value': st.column_config.TextColumn(width="large", help='Value of the item')
                    }

                    st.dataframe(item.dataframe() , row_height = 20 , column_config = col_config)
                    item.wait_until_completion()
                    if item.status == 'complete':
                        st.success(f'Script Completed' , icon = ":material/add_task:")
                    elif item.status == 'error':
                        st.error(f'Script Failed' , icon = ":material/error:")