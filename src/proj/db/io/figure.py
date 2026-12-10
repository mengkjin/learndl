"""Render Matplotlib figures to a PDF and atomically install the completed file."""
from __future__ import annotations
from pathlib import Path
from threading import RLock
from uuid import uuid4

from src.proj.log import Logger
from src.proj.core import strPath , lit
from src.proj.util.functional.mpl_config import configure_matplotlib

__all__ = ['figs_to_pdf', 'figure_io_lock']

figure_io_lock = RLock()

_NONCHAR_STRIP = str.maketrans({"\ufeff": "", "\ufffe": "", "\uffff": ""})

def _sanitize_figure_text(fig) -> None:
    """Strip non-characters from all text objects in figure.

    Matplotlib may warn when rendering non-characters like U+FFFE.
    """
    from matplotlib.figure import Figure
    from matplotlib.text import Text
    assert isinstance(fig , Figure) , f'fig must be a matplotlib figure , but got {type(fig)}'
    for obj in fig.findobj(match=Text):
        try:
            s = obj.get_text()
        except Exception:
            continue
        if isinstance(s, str) and any(ch in s for ch in ("\ufeff", "\ufffe", "\uffff")):
            obj.set_text(s.translate(_NONCHAR_STRIP))

def figs_to_pdf(
    figs , path : strPath , prefix : str | None = None , 
    indent : int = 1 , vb_level : lit.VerbosityLevel = 3 ,
    close : bool = True ,
) -> bool:
    """Save figures to one PDF and optionally close each figure.

    Uses the process Agg default so this is safe on ``AsyncSaver`` worker threads.
    Pass ``close=False`` if the caller must retain live figures (e.g. interactive GUI).

    Returns:
        True when the PDF was written.
    """
    if not figs:
        return False
    target = Path(path)
    staged = target.with_name(f'.{target.name}.{uuid4().hex}.tmp')
    with figure_io_lock:
        configure_matplotlib()
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages

        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with PdfPages(staged) as pdf:
                for fig in figs.values():
                    _sanitize_figure_text(fig)
                    pdf.savefig(fig)
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
            if close:
                for fig in figs.values():
                    plt.close(fig)
    if prefix: 
        Logger.footnote(f'{prefix} saved to {path}' , indent = indent , vb_level = vb_level)
    return True
