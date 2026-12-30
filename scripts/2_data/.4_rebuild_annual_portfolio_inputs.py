#!/usr/bin/env python3
# coding: utf-8
# author: Release maintainer
# date: 2026-12-10
# description: Rebuild Annual Portfolio Inputs
# content: Rebuild all available annual portfolio inputs or only the specified years.
# email: False
# mode: shell

"""Manually rebuild annual portfolio inputs after a historical source correction."""

import argparse

from src.proj import Logger
from src.ops.tasks import ScriptTool


@ScriptTool('rebuild_annual_portfolio_inputs')
def main(years=None):
    from src.res.portfolio.construction.annual_publish import rebuild

    Logger.info(f'Published annual portfolio inputs for years {rebuild(years)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, action='append', dest='years')
    main(**vars(parser.parse_args()))
