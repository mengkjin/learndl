#!/bin/bash
# Bootstrap the common Python launcher without loading machine configuration.
LEARNDL_LAUNCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1

learndl_bootstrap_python() {
    if [ -n "${LEARNDL_PYTHON:-}" ]; then
        case "$LEARNDL_PYTHON" in
            /*) command -v "$LEARNDL_PYTHON" ;;
            *)
                if [ -x "$LEARNDL_LAUNCH_ROOT/$LEARNDL_PYTHON" ]; then
                    printf '%s\n' "$LEARNDL_LAUNCH_ROOT/$LEARNDL_PYTHON"
                else
                    command -v "$LEARNDL_PYTHON"
                fi
                ;;
        esac
    elif [ -x "$LEARNDL_LAUNCH_ROOT/.venv/bin/python" ]; then
        printf '%s\n' "$LEARNDL_LAUNCH_ROOT/.venv/bin/python"
    else
        command -v python3 || command -v python
    fi
}

learndl_launch() {
    local python
    python="$(learndl_bootstrap_python)" || {
        printf '%s\n' 'Cannot locate Python for this checkout. Set LEARNDL_PYTHON or create .venv.' >&2
        return 1
    }
    cd "$LEARNDL_LAUNCH_ROOT" || return 1
    exec "$python" -m src.automation.launcher "$@"
}
