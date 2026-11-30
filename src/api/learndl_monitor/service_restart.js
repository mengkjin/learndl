/* The console stays available while the service process itself is restarting. */
function bindServiceRestart(button, lang) {
  const en = lang === 'en';
  const caption = en ? 'Restart service' : '重启服务';
  if (!button.disabled) button.textContent = caption;
  button.onclick = () => {
    if (button.disabled || !window.confirm(en ? 'Restart this service now?' : '现在重启这个服务？')) return;
    const bridge = new URL('/service-restart', location.origin);
    bridge.port = button.dataset.consolePort;
    button.disabled = true;
    button.textContent = en ? 'Restarting…' : '重启中…';
    const frame = document.createElement('iframe');
    frame.hidden = true;
    frame.title = caption;
    frame.src = bridge.href;
    const stop = message => {
      clearTimeout(timer);
      window.removeEventListener('message', receive);
      frame.remove();
      button.disabled = false;
      button.textContent = caption;
      if (message) window.alert(message);
    };
    const unavailable = en ? 'Could not reach the console to verify the restart.' : '无法连接控制台以确认重启状态。';
    let timer = setTimeout(() => stop(unavailable), 10000);
    function receive(event) {
      if (event.origin !== bridge.origin || event.source !== frame.contentWindow) return;
      const data = event.data;
      if (data?.type === 'monitor-restart-accepted') {
        clearTimeout(timer);
        timer = setTimeout(() => stop(unavailable), 120000);
      } else if (data?.type === 'monitor-restart-error') {
        stop(data.message || unavailable);
      } else if (data?.type === 'monitor-restart-ready') {
        const destination = new URL(location.href);
        destination.port = data.port;
        if (button.dataset.service === 'storage') destination.pathname = data.path;
        destination.searchParams.set('lang', lang);
        stop();
        location.replace(destination.href);
      }
    }
    window.addEventListener('message', receive);
    frame.onload = () => frame.contentWindow.postMessage({
      type:'monitor-restart', service:button.dataset.service, pid:Number(button.dataset.pid), lang,
    }, bridge.origin);
    document.body.append(frame);
  };
}
