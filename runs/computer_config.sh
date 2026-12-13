#!/bin/bash
# Compatibility functions for operators sourcing the checkout configuration.
source "$(dirname "${BASH_SOURCE[0]}")/_launcher.sh"

get_short_name() {
    hostname | cut -d'.' -f1
}

get_computer_config() {
    local python
    python="$(learndl_bootstrap_python)" || return 1
    printf '%s|%s\n' "$LEARNDL_LAUNCH_ROOT" "$python"
}

show_computer_info() {
    printf 'Host: %s\nOS: %s\nCheckout: %s\n' "$(get_short_name)" "${OSTYPE:-unknown}" "$LEARNDL_LAUNCH_ROOT"
}

list_known_computers() {
    printf 'Machine profiles: %s/.secret/machines.yaml (or machines.json)\n' "$LEARNDL_LAUNCH_ROOT"
}
