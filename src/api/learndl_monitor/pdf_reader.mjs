import {getDocument, GlobalWorkerOptions} from '/pdfjs-5.7.284/pdf.min.mjs';

const assets = '/pdfjs-5.7.284/';
GlobalWorkerOptions.workerSrc = assets + 'pdf.worker.min.mjs';

export async function showPdf(target, bytes, {button, translate, fail, signal}) {
  const task = getDocument({
    data: bytes,
    cMapUrl: assets + 'cmaps/',
    standardFontDataUrl: assets + 'standard_fonts/',
    iccUrl: assets + 'iccs/',
    wasmUrl: assets + 'wasm/',
    isEvalSupported: false,
  });
  const close = () => { task.destroy().catch(() => {}); };
  signal.addEventListener('abort', close, {once:true});
  if (signal.aborted) { close(); return; }
  const documentPdf = await task.promise;
  if (signal.aborted) return;

  let number = 1, zoom = 1, revision = 0;
  const toolbar = document.createElement('div');
  const readingArea = document.createElement('div');
  const indicator = document.createElement('output');
  const previous = button('previous', () => { number--; draw().catch(fail); });
  const next = button('next', () => { number++; draw().catch(fail); });
  const smaller = button('zoomOut', () => { zoom /= 1.25; draw().catch(fail); });
  const larger = button('zoomIn', () => { zoom *= 1.25; draw().catch(fail); });
  toolbar.className = 'actions';
  readingArea.className = 'pdf-page';
  toolbar.append(previous, indicator, next, smaller, larger);
  target.replaceChildren(toolbar, readingArea);

  async function draw() {
    const current = ++revision;
    const page = await documentPdf.getPage(number);
    if (signal.aborted || current !== revision) return;
    const original = page.getViewport({scale:1});
    const base = Math.min(2, Math.max(1, readingArea.clientWidth) / original.width);
    const viewport = page.getViewport({scale:base * zoom});
    const density = Math.min(devicePixelRatio || 1, 4096 / Math.max(viewport.width, viewport.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.floor(viewport.width * density));
    canvas.height = Math.max(1, Math.floor(viewport.height * density));
    canvas.style.width = viewport.width + 'px';
    canvas.setAttribute('aria-label', translate('pdfPage') + ' ' + number);
    await page.render({canvas, viewport, transform:[density, 0, 0, density, 0, 0]}).promise;
    if (!signal.aborted && current === revision) readingArea.replaceChildren(canvas);
  }
  function update() {
    indicator.textContent = number + ' / ' + documentPdf.numPages;
    previous.disabled = number <= 1;
    next.disabled = number >= documentPdf.numPages;
    smaller.disabled = zoom < 0.65;
    larger.disabled = zoom > 2.9;
  }
  toolbar.addEventListener('click', () => queueMicrotask(update));
  update();
  await draw();
}
