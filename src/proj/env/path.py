"""Canonical project directory layout and file helpers (YAML/JSON IO, templates, copies)."""
from __future__ import annotations

import shutil , yaml , sys , json

from datetime import datetime
from pathlib import Path
from typing import Any
from string import Template

from .machine import MACHINE

__all__ = ['PATH', 'custom_results', 'storage_reports']


def custom_results(project_root: Path | str) -> Path:
    return Path(project_root) / 'results' / 'custom'


def storage_reports(project_root: Path | str) -> Path:
    return custom_results(project_root) / 'storage_reports'


class PATH:
    """
    Path structure for the project
    examples:
        PATH.main
        PATH.scpt
        PATH.fac_def
        PATH.conf
    """

    # major paths
    main            = MACHINE.main_path
    share_folder    = MACHINE.share_folder
    production      = MACHINE.production_path

    # main paths (in the environment)
    scpt        = main.joinpath('scripts')
    srcs        = main.joinpath('src')
    runs        = main.joinpath('runs')
    conf        = main.joinpath('configs') # configs folder and subfolders
    resource    = main.joinpath('.resources') # resouces folder (for update)
    
    logs        = main.joinpath('.logs') # logs folder and subfolders
    local       = main.joinpath('.local_resources')

    # subpaths
    fac_def     = srcs.joinpath('res' , 'factor' , 'defs')
    template    = resource.joinpath('templates') # templates folder and subfolders
    
    lc_share    = local.joinpath('shared')
    lc_machine  = local.joinpath(MACHINE.name)
    
    app_db      = lc_machine.joinpath('app_db')
    runtime     = lc_machine.joinpath('runtime')
    cache       = lc_machine.joinpath('cache')
    optuna      = lc_machine.joinpath('optuna')
    tsboard     = lc_machine.joinpath('tensorboard')
    email_outbox = lc_machine.joinpath('email_outbox')

    sched          = conf.joinpath('schedule' , 'current')
    sched_linear   = conf.joinpath('schedule', 'linear')
    sched_archive  = conf.joinpath('schedule' , 'archive')
    sched_worklists = conf.joinpath('schedule' , 'worklists')
    sched_shared   = lc_share.joinpath('schedule_model')

    # production paths (in the production environment, i.e. the base path of the project)
    data        = production.joinpath('data')
    result      = production.joinpath('results')
    model       = production.joinpath('models')

    db          = data.joinpath('DataBase')
    export      = data.joinpath('Export')
    interim     = data.joinpath('Interim')
    miscel      = data.joinpath('Miscellaneous')
    updater     = data.joinpath('Updater')

    datablock   = interim.joinpath('DataBlock')
    minibatch   = interim.joinpath('MiniBatch')
    checkpoint  = interim.joinpath('Checkpoint')
    datacache   = interim.joinpath('DataCache')
    histnorm    = interim.joinpath('HistNorm')

    factor      = export.joinpath('stock_factor') # must not change name
    pred        = export.joinpath('model_prediction') # must not change name
    fmp_port    = export.joinpath('factor_model_port')
    fmp_acc     = export.joinpath('factor_model_account')
    trade_port  = export.joinpath('trading_portfolio')

    rslt_custom = custom_results(production)
    rslt_external = result / 'external'
    rslt_test = result / 'test'
    rslt_gp = result / 'gp'
    rslt_factor = result.joinpath('factor')
    rslt_trade  = result.joinpath('trade')

    model_nn      = model.joinpath('nn')
    model_boost   = model.joinpath('boost')
    model_linear  = model.joinpath('linear')
    model_factor  = model.joinpath('factor')
    model_st      = model.joinpath('st')
    model_archive = model.joinpath('archive')

    @staticmethod
    def relocated_result(path: Path | str, project_root: Path | str, category: str) -> Path:
        """Resolve a stored pre-0.7.4 result path without changing the stored value."""
        root = Path(project_root).resolve()
        path = (root / Path(path).expanduser()).resolve()
        old = root / 'results' / category
        if path.is_relative_to(old):
            return (custom_results(root) / category / path.relative_to(old)).resolve()
        return path

    @classmethod
    def relative(cls , path : Path | str) -> Path:
        """Return a path relative to the production path"""
        path = Path(path)
        if path.is_relative_to(cls.production):
            return path.relative_to(cls.production)
        elif path.is_relative_to(cls.main):
            return path.relative_to(cls.main)
        else:
            return path

    @classmethod
    def path_at_machine(cls , path : Path | str , machine_name : str) -> Path | str:
        """Return a path under the selected machine (maybe another machine).

        Args:
            path: Absolute or project-relative path (str re-entered as Path for recursion).
            machine_name: Host key in ``MACHINE.secret['machines']``.

        Returns:
            Equivalent path on the target machine, or the original path if not under ``main``.
        """
        if isinstance(path , str):
            path = Path(path)
            return str(cls.path_at_machine(Path(path) , machine_name))
        else:
            if path.is_relative_to(MACHINE.main_path) or path.is_relative_to(cls.production):
                return MACHINE.machine_main_path(machine_name).joinpath(cls.relative(path))
            else:
                return path
        
    @staticmethod
    def read_yaml(yaml_file : Path | str , **kwargs) -> dict[str, Any]:
        """Read yaml file"""
        yaml_file = Path(yaml_file)
        if yaml_file.suffix == '' and yaml_file.with_suffix('.yaml').exists():
            yaml_file = yaml_file.with_suffix('.yaml')
        if not yaml_file.exists():
            sys.stderr.write(f'\u001b[31m\u001b[1m{yaml_file} does not exist!\u001b[0m\n')
            return {}
        with open(yaml_file  , encoding='utf-8' , **kwargs) as f:
            d = yaml.safe_load(f)
        return d

    class IndentedDumper(yaml.Dumper):
        """YAML Dumper that keeps block-style indentation for nested lists."""
        def increase_indent(self, flow=False, indentless=False):
            """Match parent indent behavior but never use ``indentless`` (lists stay indented)."""
            return super().increase_indent(flow, False)

    @classmethod
    def dump_yaml(cls , data , yaml_file : Path | str , * , indent = 2 , overwrite = False , **kwargs) -> None:
        """Dump data to yaml file"""
        assert isinstance(data , dict) , type(data)
        yaml_file = Path(yaml_file)
        yaml_file.parent.mkdir(parents=True, exist_ok=True)
        assert yaml_file.suffix == '.yaml' , yaml_file
        assert not yaml_file.exists() or not yaml_file.stat().st_size or overwrite , f'{yaml_file} already exists'
        with open(yaml_file , 'w' , encoding='utf-8' , **kwargs) as f:
            yaml.dump(data ,  f , Dumper = cls.IndentedDumper , indent = indent , **kwargs)

    @staticmethod
    def read_json(json_file : Path | str , encoding = 'utf-8' , **kwargs) -> dict[str, Any]:
        """Read json file"""
        json_file = Path(json_file)
        if json_file.suffix == '' and json_file.with_suffix('.json').exists():
            json_file = json_file.with_suffix('.json')
        if not json_file.exists():
            sys.stderr.write(f'\u001b[31m\u001b[1m{json_file} does not exist!\u001b[0m\n')
            return {}
        with open(json_file  , encoding = encoding , **kwargs) as f:
            d = json.load(f)
        return d

    @staticmethod
    def dump_json(data , json_file : Path | str , ensure_ascii = False , indent = 4 , overwrite = False , **kwargs) -> None:
        """Dump data to json file"""
        assert isinstance(data , dict) , type(data)
        json_file = Path(json_file)
        json_file.parent.mkdir(parents=True, exist_ok=True)
        assert json_file.suffix == '.json' , json_file
        assert not json_file.exists() or not json_file.stat().st_size or overwrite , f'{json_file} already exists'
        with open(json_file , 'w' , encoding='utf-8' , **kwargs) as f:
            json.dump(data , f , ensure_ascii = ensure_ascii , indent = indent , **kwargs)

    @staticmethod
    def copytree(src : Path | str , dst : Path | str) -> None:
        """Copy entire directory"""
        shutil.copytree(src , dst)

    @staticmethod
    def copyfiles(src : Path | str , dst : Path | str , bases : list[str]) -> None:
        """Copy files from source to destination"""
        [shutil.copyfile(f'{src}/{base}' , f'{dst}/{base}') for base in bases]

    @staticmethod
    def deltrees(dir : Path | str , bases : list[str]) -> None:
        """Delete sub folders in the directory"""
        for base in bases:
            sys.stderr.write(f'\u001b[31m\u001b[1mDeleting {base} in {dir}\u001b[0m\n')
            shutil.rmtree(f'{dir}/{base}')

    @staticmethod
    def file_modified_date(path : Path | str , default = 19970101) -> int:
        """Get the modified date of the file in '%Y%m%d' format"""
        path = Path(path)
        if path.exists():
            return int(datetime.fromtimestamp(path.stat().st_mtime).strftime('%Y%m%d'))
        else:
            return default

    @staticmethod
    def file_modified_time(path : Path | str , default = 19970101000000) -> int:
        """Get the modified time of the file in '%Y%m%d%H%M%S' format"""
        path = Path(path)
        if path.exists():
            return int(datetime.fromtimestamp(path.stat().st_mtime).strftime('%Y%m%d%H%M%S'))
        else:
            return default
        
    @classmethod
    def list_files(cls , directory : Path | str , fullname = False , recur = False) -> list[Path]:
        """List all files in directory"""
        if isinstance(directory , str): 
            directory = Path(directory)
        if recur:
            paths = [p for p in directory.rglob('*') if p.is_file()]
        else:
            paths = [p for p in directory.iterdir()]
        paths = [p.absolute() for p in paths] if fullname else [p.relative_to(directory) for p in paths]
        paths = cls.filter_paths(paths)
        return paths

    @staticmethod
    def filter_paths(paths : list[Path] , ignore_prefix = ('.' , '~')) -> list[Path]:
        """Filter paths by ignoring certain prefixes"""
        return [p for p in paths if not p.name.startswith(ignore_prefix)]

    @classmethod
    def load_template(cls , *args : str) -> Template:
        """Load template from template folder"""
        path = cls.template.joinpath(*args)
        assert path.exists() , f'{path} does not exist'
        assert path.is_file() , f'{path} is not a file'
        return Template(path.with_suffix('.template').read_text())

    @classmethod
    def load_templates(cls , *args : str) -> dict[str, Template]:
        """Load template from template folder"""
        path = cls.template.joinpath(*args)
        assert path.exists() , f'{path} does not exist'
        assert path.is_dir() , f'{path} is not a directory'
        templates = {}
        for file in path.iterdir():
            if not (file.is_file() and file.suffix == '.template'):
                continue
            templates[file.stem] = Template(file.read_text())
        return templates

    @classmethod
    def mkdir_path(cls) -> None:
        """Explicitly initialize all project directories for legacy provisioning."""
        for name in dir(cls):
            member = getattr(cls , name)
            if isinstance(member , Path) and not member.is_file() and (member.is_relative_to(cls.main) or member.is_relative_to(cls.production)):
                member.mkdir(parents=True , exist_ok=True)
