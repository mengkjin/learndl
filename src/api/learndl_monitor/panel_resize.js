// Let the panel keep its natural size until the user sets a dimension.
function bindPanelResize(handle, panel, {
  axis, owner = panel, property, key, min, max, initial,
  read = () => Number(localStorage.getItem(key)) || null,
  save = value => value === null ? localStorage.removeItem(key) : localStorage.setItem(key, value),
}) {
  const horizontal = axis === 'x', position = horizontal ? 'clientX' : 'clientY';
  const dimension = horizontal ? 'width' : 'height';
  const smaller = horizontal ? 'ArrowLeft' : 'ArrowUp';
  const larger = horizontal ? 'ArrowRight' : 'ArrowDown';
  const listeners = new AbortController();
  const listen = (element, event, callback) => element.addEventListener(event, callback, {signal:listeners.signal});
  let drag;

  const minimum = typeof min === 'function' ? min : () => min;
  const maximum = lower => Math.max(lower, max());
  const write = size => {
    const lower = minimum(), upper = maximum(lower);
    const value = size == null ? null : Math.round(Math.max(lower, Math.min(upper, size)));
    if (value == null) owner.style.removeProperty(property);
    else owner.style.setProperty(property, value + 'px');
    handle.setAttribute('aria-valuemin', lower);
    handle.setAttribute('aria-valuemax', upper);
    handle.setAttribute('aria-valuenow', value ?? Math.round(panel.getBoundingClientRect()[dimension]));
    return value;
  };
  const restore = () => write(read() ?? initial?.() ?? null);
  handle.setAttribute('role', 'separator');
  handle.setAttribute('aria-orientation', horizontal ? 'vertical' : 'horizontal');
  handle.setAttribute('aria-controls', panel.id);
  handle.tabIndex = 0;

  listen(handle, 'pointerdown', event => {
    if (event.button !== 0 || drag) return;
    event.preventDefault();
    drag = {pointer:event.pointerId, coordinate:event[position], size:panel.getBoundingClientRect()[dimension]};
    handle.setPointerCapture(event.pointerId);
    handle.classList.add('dragging');
  });
  listen(handle, 'pointermove', event => {
    if (drag?.pointer === event.pointerId) drag.value = write(drag.size + event[position] - drag.coordinate);
  });
  listen(handle, 'lostpointercapture', event => {
    if (drag?.pointer !== event.pointerId) return;
    if (drag.value != null) save(drag.value);
    drag = null;
    handle.classList.remove('dragging');
  });
  listen(handle, 'keydown', event => {
    if (![smaller, larger, 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const current = panel.getBoundingClientRect()[dimension];
    const lower = minimum();
    const target = {[smaller]:current - 16, [larger]:current + 16, Home:lower, End:maximum(lower)}[event.key];
    save(write(target));
  });
  listen(handle, 'dblclick', () => {
    save(null);
    restore();
  });
  listen(handle, 'focus', () => {
    const lower = minimum();
    handle.setAttribute('aria-valuemin', lower);
    handle.setAttribute('aria-valuemax', maximum(lower));
    handle.setAttribute('aria-valuenow', Math.round(panel.getBoundingClientRect()[dimension]));
  });
  listen(window, 'resize', () => { if (!drag) restore(); });
  restore();
  return () => listeners.abort();
}

// A collapsed list keeps a narrow rail at the left edge of its detail view.
function bindSidebarToggle(layout, button, key, label) {
  function update() {
    const collapsed = layout.classList.contains('collapsed');
    button.setAttribute('aria-expanded', String(!collapsed));
    button.title = label(collapsed);
    button.setAttribute('aria-label', button.title);
  }
  const saved = localStorage.getItem(key);
  layout.classList.toggle('collapsed', saved === null ? matchMedia('(max-width:760px)').matches : saved === '1');
  button.addEventListener('click', () => {
    const collapsed = layout.classList.toggle('collapsed');
    localStorage.setItem(key, collapsed ? '1' : '0');
    update();
  });
  update();
  return update;
}
