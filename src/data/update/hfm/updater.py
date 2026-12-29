"""Publish and import JinMeng risk-model and longcl updater archives."""
from __future__ import annotations
from io import BytesIO
import os
import tarfile
import numpy as np
import pandas as pd
from pyarrow import feather

from datetime import datetime
from functools import reduce
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from src.proj import PATH , MACHINE , DB , Base , Save
from src.proj.db.io.output_lock import output_lock
from src.proj.db.io.table_schema import normalize_arrow
from src.shared.file_ops import fsync_dir

from .jsfetcher import JSFetcher

__all__ = ['JSDataUpdater']

def _transfer_table(source, target: Path, destination: Path | BytesIO) -> None:
    """Re-encode an incoming HFM table while retaining physical values and types."""
    table = normalize_arrow(feather.read_table(source), path=target)
    feather.write_feather(table, destination, compression='lz4')


class JSDataUpdater(Base.BoundLogger):
    """
    in JS environment, update js source data from jinmeng's terminal
    must update after the original R database is updated
    """
    UPDATER_BASE        = PATH.data
    UPDATER_TITLE       = 'DB_updater'
    UPDATER_SEARCH_DIRS = [PATH.updater , Path('/home/mengkjin/workspace/SharedFolder')] if MACHINE.platform_server else [PATH.updater]

    def __init__(self , * , indent: int = 0 , vb_level: int = 1 , **kwargs):
        """Create a new timestamped tar archive path and initialise result tracking lists."""
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.Updater = self.get_new_updater()
        self.Success = []
        self.Failed  = []

    @classmethod
    def get_updater_paths(cls):
        """Return sorted paths of all existing updater tar files across search directories."""
        # order matters!

        paths : list[Path] = []
        for sdir in cls.UPDATER_SEARCH_DIRS:
            try:
                add_paths = [p for p in sdir.iterdir() if p.name.startswith(cls.UPDATER_TITLE + '.')]
            except FileNotFoundError:
                if sdir == PATH.updater:
                    continue
                raise
            paths.extend(add_paths)
        return paths
    
    @classmethod
    def unpack_exist_updaters(cls , del_after_dumping = True):
        """Import model data and retain original archives containing skipped entries."""
        assert MACHINE.platform_server, f'must on platform server, but got {MACHINE.name}'
        models = DB.DBPath.Parent('models')
        prefix = models.relative_to(cls.UPDATER_BASE).parts

        paths = sorted(path for path in cls.get_updater_paths() if path.name.endswith(DB.TAR_SUFFIXES))
        for archive in paths:
            skipped = 0
            retained = archive.with_name(f'.retired-{archive.name}')
            with tarfile.open(archive, 'r') as tar:
                members: dict[Path, tarfile.TarInfo] = {}
                for member in tar:
                    path = PurePosixPath(member.name)
                    target = cls.UPDATER_BASE / path
                    if (path.parts[:len(prefix)] != prefix or '..' in path.parts
                            or not (member.isfile() or member.isdir())
                            or not target.resolve().is_relative_to(models)):
                        skipped += 1
                        continue
                    if member.isfile():
                        if path.suffix != '.feather':
                            skipped += 1
                            continue
                        if target in members:
                            raise ValueError(f'Duplicate HFM table {member.name} in {archive}')
                        members[target] = member
                if skipped and del_after_dumping and (retained.exists() or retained.is_symlink()):
                    raise FileExistsError(retained)
                if members:
                    models.mkdir(parents=True, exist_ok=True)
                    # Validate and stage each member before publishing any live table.
                    with TemporaryDirectory(dir=models, prefix='.hfm-import-') as directory:
                        staged: dict[Path, Path] = {}
                        for index, (target, member) in enumerate(members.items()):
                            source = tar.extractfile(member)
                            if source is None:
                                raise ValueError(f'Missing HFM table {member.name} in {archive}')
                            pending = Path(directory) / f'{index}.feather'
                            with source:
                                _transfer_table(source, target, pending)
                            with pending.open('rb') as stream:
                                os.fsync(stream.fileno())
                            staged[target] = pending
                        for target, pending in staged.items():
                            with output_lock(target):
                                pending.replace(target)
                                fsync_dir(target.parent)
            if skipped:
                cls.logger.warning(f'{archive}: skipped {skipped} entries outside the supported models data')
                if del_after_dumping:
                    archive.rename(retained)
            elif del_after_dumping:
                archive.unlink()

    @classmethod
    def get_new_updater(cls):
        """Return a timestamped path for a new tar updater archive."""
        stime = datetime.now().strftime('%y%m%d%H%M%S')
        return PATH.updater.joinpath(f'{cls.UPDATER_TITLE}.{stime}.tar')

    def get_db_params(self , db_src):
        """Build the fetchers for the HFM model tables."""
        keys = ('risk_exp', 'risk_cov', 'risk_spec', 'longcl_exp') if db_src == 'models' else ()
        return [JSFetcher(db_src, key) for key in keys]
    
    def handle_result(self , result , target_path : Path , result_dict = None):
        """
        Persist a fetcher result and add it to the current tar archive.

        Supports ``pd.DataFrame`` (saves to DB format), ``Path`` (adds a normalized table),
        and ``None`` (no-op).  Appends to ``self.Success`` or ``self.Failed``
        accordingly.
        """
        abs_path = str(target_path.absolute())
        rel_path = PurePosixPath(*target_path.relative_to(self.UPDATER_BASE).parts).as_posix()
        if isinstance(result, (pd.DataFrame, Path)):
            self.Updater.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(result , pd.DataFrame):
            with output_lock(target_path):
                if not Save.df(result, target_path, prefix='JS Data'):
                    raise OSError(f'Could not publish HFM table: {target_path}')
                with tarfile.open(self.Updater, 'a') as tar:
                    tar.add(abs_path, arcname=rel_path)
            self.Success.append(target_path)
            target_str = f'Updated ~ {rel_path}'
        elif isinstance(result , Path):
            contents = BytesIO()
            _transfer_table(result, target_path, contents)
            member = tarfile.TarInfo(rel_path)
            member.size = contents.getbuffer().nbytes
            contents.seek(0)
            with tarfile.open(self.Updater, 'a') as tar:
                tar.addfile(member, contents)
            self.Success.append(target_path)
            target_str = f'Updated ~ {rel_path}'
        elif result is None:
            target_str = None
        else:
            self.Failed.append(result)
            target_str = f'Failed ~ {rel_path}'
            
        if result_dict is not None: 
            result_dict[target_path] = result
        return target_str

    def fetch_by_name(self , db_src):
        params = self.get_db_params(db_src)
        result = None # {}
        for param in params:
            start_time = datetime.now()
            df , target_path = param()
            target_str = self.handle_result(df , target_path , result)
            if target_str: 
                self.logger.success(f'Fetching {target_str}! Cost {Base.Since(start_time)}')
        return result
    
    def fetch_by_date(self , db_src , start = None , end = None , force = False):
        params = self.get_db_params(db_src)
        if not params: 
            return
        result = None # {}
        update_dates = [par.get_update_dates(start=start,end=end,force=force) for par in params]
        full_dates = reduce(np.union1d, update_dates)
        update_cond  = np.stack([np.isin(full_dates , dts) for dts in update_dates] , -1)
        for i , date in enumerate(full_dates):
            for cond , param in zip(update_cond[i] , params):
                if not cond: 
                    continue
                start_time = datetime.now()
                df , target_path = param(date)
                target_str = self.handle_result(df , target_path , result)
                if target_str: 
                    self.logger.success(f'Fetching {target_str}! Cost {Base.Since(start_time)}')
        return result

    def fetch_all(self ,start = None , end = None , force = False):
        # selected DB is totally refreshed , so delete first
        if not MACHINE.belong_to_jinmeng: 
            return

        self.fetch_by_date('models', start, end, force=force)

    def print_unfetch(self):
        [self.logger.stdout(fail) for fail in self.Failed]

    @classmethod
    def update_hfm_terminal(cls):
        assert not MACHINE.platform_server , f'{MACHINE.name} is platform server, must on terminal machine'
        if not MACHINE.belong_to_hfm: 
            return
        with cls.logger.paragraph('Update JSData Update Files' , 3):
            Updater = cls()
            Updater.fetch_all()
            Updater.print_unfetch()
            
    @classmethod
    def update_server(cls):
        assert MACHINE.platform_server , f'{MACHINE.name} is not platform server, must on platform server machine'

        with cls.logger.paragraph('Unpack JSData Update Files' , 3):
            cls.unpack_exist_updaters(del_after_dumping=True)

    @classmethod
    def update(cls):
        """
        in JS environment, update js source data from jinmeng's terminal
        1. In terminal, update js source data from R project to updaters
        2. In server, unpack update files and move to Database
        """
        if MACHINE.platform_server:
            cls.update_server()
        elif MACHINE.belong_to_jinmeng and MACHINE.belong_to_hfm:
            cls.update_hfm_terminal()
        else:
            ...

