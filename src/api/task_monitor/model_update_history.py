"""Project the same model update activity from live and archived task records."""
from __future__ import annotations

import argparse
import json

__all__ = ['main']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Persist the derived classification index')
    args = parser.parse_args(argv)
    from src.ops.tasks.model_update_history import review_history
    from src.proj import Logger, PATH
    from src.shared.artifact_config import Config

    summary = review_history(Config.load(), PATH.runtime, PATH.email_outbox, apply=args.apply)
    Logger.stdout(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
