#!/usr/bin/env python
# description: Refresh model dependencies
# content: Rebuild the local dependency graph after manually changing model directories or input configurations
# email: False
# mode: shell

from src.proj.util.script import ScriptResult
from src.ops.tasks import ScriptTool


@ScriptTool('refresh_model_dependencies', email=False)
def main():
    from src.api.pkgs.model import ModelAPI

    ModelAPI.refresh_model_dependencies()
    return ScriptResult.success()


if __name__ == '__main__':
    raise SystemExit(main().exit_code)
