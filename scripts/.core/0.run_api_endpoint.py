#! /usr/bin/env python3
# author: jinmeng
# date: 2026-04-22
# description: Run Api Interaction
# content: Subprocess entry for Streamlit API console — resolves endpoint_id and runs through api-mode ScriptTool.
# email: False
# mode: shell

from typing import Any

from src.api.util.contract import APIEndpoint
from src.proj.util.script import ScriptTool

@ScriptTool("run_api_interaction" , "@qualname" , markdown_catcher = True)
def main(qualname: str = "" , **kwargs: Any) -> Any:
    endpoint = APIEndpoint.from_qualname(qualname)
    out = endpoint.execute(**kwargs)
    return out


if __name__ == "__main__":
    raise SystemExit(main().exit_code)
