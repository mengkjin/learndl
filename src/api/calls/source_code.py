"""
Direct calls related to source code management of this project.
1. git management
2. check code issues
3. check dependency version
"""
from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path
from typing import cast
from collections.abc import Callable

from src.proj import MACHINE , PATH , Logger , Base
from src.proj.util.cli import AskFor
from src.api.util.direct_call import DirectCall

__all__ = [
    'GitCommitSync' , 'GitClearPull' , 
    'RunRuffPyrightCheck' , 'CheckCodeIssues' ,
    'CheckDependencyVersion' ,
]

# %% project code related operations
class GitCommitSync(DirectCall):
    """Commit and sync the code. Args: verbose_level: 0: no output, 1: only success, 2: all output"""
    category = 'Codes'
    def __init__(self , commit_message : str = 'auto commit' , verbose_level : Base.lit._0_3 = 1 , **kwargs):
        self.kwargs = kwargs | {'commit_message': commit_message, 'verbose_level': verbose_level}
    @property
    def commit_message(self) -> str:
        return self.kwargs['commit_message']
    @property
    def verbose_level(self) -> Base.lit._0_3:
        return self.kwargs['verbose_level']
    def run(self) -> None:
        prefixes = f'{MACHINE.name} >> {datetime.now().strftime('%Y%m%d')} : {self.commit_message}'
        subprocess.run(['git', 'add', '.'], check=True)
        subprocess.run(['git', 'commit', '-m', prefixes], check=True)
        subprocess.run(['git', 'pull', '--rebase'], check=True)
        subprocess.run(['git', 'push'], check=True)
        if self.verbose_level >= 1:
            Logger.success(f"Finish commit and sync")
        if self.verbose_level >= 2:
            Logger.stdout(f"Commit message: {prefixes}")

class GitClearPull(DirectCall):
    """Clear local changes and pull latest code.

    verbose_level: 0 no output, 1 head summary and file counts, 2 also pull stdout.
    """
    category = 'Codes'
    def __init__(self , verbose_level : Base.lit._0_3 = 1 , **kwargs):
        self.kwargs = kwargs | {'verbose_level': verbose_level}
    @property
    def verbose_level(self) -> Base.lit._0_3:
        verbose_level = self.kwargs['verbose_level']
        return cast(Base.lit._0_3, verbose_level)
    @staticmethod
    def _git_out(*args: str) -> str:
        completed = subprocess.run(['git', *args], capture_output=True, text=True, check=True)
        return completed.stdout.strip()
    @classmethod
    def _rev_label(cls, rev: str) -> str:
        """Short hash and subject, so the log identifies the commit without a file list."""
        return cls._git_out('log', '-1', '--format=%h  %s', rev)
    @staticmethod
    def _nlines(text: str) -> int:
        return sum(1 for line in text.splitlines() if line.strip())
    @classmethod
    def incoming_head(cls) -> str | None:
        """Read the upstream advertisement before downloading objects or touching the checkout."""
        branch = cls._git_out('symbolic-ref', 'HEAD')
        upstream = cls._git_out('for-each-ref', '--format=%(upstream:remotename)%00%(upstream:remoteref)', branch)
        remote, _, ref = upstream.partition('\0')
        if not remote or not ref:
            raise ValueError('The current branch has no configured upstream')
        target, advertised_ref = cls._git_out('ls-remote', '--exit-code', '--refs', '--', remote, ref).split('\t')
        if advertised_ref != ref:
            raise ValueError('Could not identify the configured upstream branch')
        known = subprocess.run(['git', 'cat-file', '-e', target], capture_output=True)
        if known.returncode == 0 and not cls._git_out('rev-list', '-1', target, '--not', 'HEAD'):
            return None
        return target

    def run(self, *, target: str | None = None) -> None:
        import shutil
        assert not MACHINE.platform_coding, "Git Pull is not available on coding platform"

        local_branch = self._git_out('rev-parse', '--abbrev-ref', 'HEAD')
        local_sha = self._git_out('rev-parse', 'HEAD')
        local_head = self._rev_label('HEAD')
        # porcelain -uall: tracked edits plus every untracked file reset/clean will drop
        n_cleared = self._nlines(self._git_out('status', '--porcelain', '--untracked-files=all'))

        # The upgrade terminal shows Git transfer progress during a large fetch.
        subprocess.run(['git', 'fetch'], capture_output=target is None, text=True, check=True)
        remote_branch = self._git_out('rev-parse', '--abbrev-ref', '@{u}')
        remote_sha = self._git_out('rev-parse', '@{u}')
        if target is not None:
            if remote_sha != target:
                raise ValueError('Upstream changed during fetch. Run upgrade again.')
            if self._git_out('merge-base', 'HEAD', target) != local_sha:
                raise ValueError('Upgrade requires a fast-forward. Inspect the divergent local branch.')
            from src.automation.scheduling.process_contracts import check_transition
            check_transition(Path.cwd(), local_sha, target)
        remote_head = self._rev_label('@{u}')
        n_behind = int(self._git_out('rev-list', '--count', 'HEAD..@{u}'))
        # triple-dot: files incoming commits touch, excluding commits that exist only locally
        n_pulled = self._nlines(self._git_out('diff', '--name-only', 'HEAD...@{u}'))
        if local_sha == remote_sha:
            update = 'up to date'
        elif n_behind:
            update = f'{n_behind} commits'
        else:
            update = 'none, local is ahead'

        # discard worktree and untracked files; commit history is left for pull to reconcile
        subprocess.run(['git', 'reset', '--hard', 'HEAD'], capture_output=True, text=True, check=True)
        subprocess.run(['git', 'clean', '-fd'], capture_output=True, text=True, check=True)
        update_args = ['merge', '--ff-only', target] if target is not None else ['pull']
        result = subprocess.run(['git', *update_args], capture_output=True, text=True, check=True)
        if self.verbose_level >= 1:
            Logger.stdout_pairs(
                {
                    f'Local HEAD ({local_branch})': local_head,
                    f'Remote HEAD ({remote_branch})': remote_head,
                    'Remote update': update,
                    'Pulled files': n_pulled,
                    'Local files cleared': n_cleared,
                },
                title='Git clear and pull',
            )
            Logger.success('Clear local changes and pull done')
        if self.verbose_level >= 2:
            Logger.stdout(result.stdout)
        
        clear_roots = [PATH.srcs , PATH.scpt , PATH.conf , PATH.resource]
        all_folders = [path for root in clear_roots for path in root.rglob('*/') if path.is_dir()]
        empty_folders = []
        for folder in all_folders[::-1]:
            if not [x for x in folder.iterdir() if x.name != '__pycache__']:
                subfiles = [x for x in folder.rglob('*') if x.is_file()]
                if not len(subfiles):
                    if self.verbose_level >= 2:
                        Logger.stdout(f"Removing empty folder: {folder}" , indent = 1)
                    folder.rmdir()
                    empty_folders.append(folder)
                elif all([x.suffix == '.pyc' for x in subfiles]):
                    if self.verbose_level >= 2:
                        Logger.stdout(f"Removing folder with only pyc files: {folder}" , indent = 1)
                    shutil.rmtree(folder)
                    empty_folders.append(folder)
                else:
                    Logger.error(f"Error removing folder: {folder}:")
                    Logger.error(f"Subfiles: {subfiles}")
        if self.verbose_level >= 1:
            Logger.success(f"Removed {len(empty_folders)} empty folders done")

class RunRuffPyrightCheck(DirectCall):
    """Run ruff pyright check on the project code. """
    category = 'Codes'
    @classmethod
    def check_args(cls , check_name : str) -> list[str]:
        if check_name == 'ruff':
            return ['ruff' , 'check' , 'src' , 'scripts']
        elif check_name == 'pyright':
            return ['pyright' , 'src' , 'scripts']
        else:
            raise ValueError(f"Invalid check name: {check_name}")
    def run(self) -> None:
        for check_name in ['ruff' , 'pyright']:
            Logger.note(f"Running {check_name} check on the project code...")
            ret = subprocess.run(self.check_args(check_name) , capture_output=True, text=True, check=False)
            Logger.success(f"{check_name.title()} check passed.") if ret.returncode == 0 else Logger.alert2(f"{check_name.title()} check failed: ")
            if ret.stdout.strip():
                Logger.stdout(ret.stdout.strip())
            if ret.stderr.strip():
                Logger.stderr(ret.stderr.strip())

class CheckDependencyVersion(DirectCall):
    """Check the dependency version in the project code if they are newer than the ones in pyproject.toml."""
    category = 'Codes'

    @classmethod
    def get_dependencies_from_toml(cls) -> dict[str, str]:
        """Parses pyproject.toml and extracts dependencies with a '>=' constraint."""
        import tomllib , re

        toml_path = PATH.main.joinpath('pyproject.toml')
        if not toml_path.exists():
            raise FileNotFoundError(f"Error: {toml_path} not found.")

        with open(toml_path, "rb") as f:
            data = tomllib.load(f)

        # Standard PEP 621 dependencies location
        dependencies = data.get("project", {}).get("dependencies", [])
        
        # Regex to capture package name and the '>=' version boundary
        # Example match: "requests>=2.28.0" -> name="requests", version="2.28.0"
        ge_pattern = re.compile(r"^([a-zA-Z0-9_\-\[\]]+)>=\s*([0-9a-zA-Z\.\-\+]+)")
        
        target_deps = {}
        for dep in dependencies:
            # Strip out environment markers or extras notation for clean parsing
            clean_dep = dep.split(";")[0].strip()
            match = ge_pattern.match(clean_dep)
            if match:
                pkg_name, min_version = match.groups()
                # Normalize package name (lowercase, dashes to underscores for imports)
                normalized_name = pkg_name.split("[")[0].lower().replace("-", "_")
                target_deps[normalized_name] = min_version

        return target_deps
    
    def check_dependency_version(self) -> None:
        import importlib.metadata
        from packaging.version import Version

        dependencies = self.get_dependencies_from_toml()

        if not dependencies:
            Logger.success("No dependencies with '>=' constraints found in pyproject.toml.")
            return

        Logger.note(f"Scanning {len(dependencies)} packages with '>=' constraints...\n")
        Logger.stdout(f"{'Package':<25} | {'pyproject.toml (>=)':<20} | {'Installed Version':<20}")
        Logger.stdout("-" * 71)

        found_newer = False
        for pkg_name, constraint_version in dependencies.items():
            try:
                # Use importlib.metadata to grab the exact installed version safely
                # Fall back to an active runtime import logic if metadata fails
                try:
                    installed_version_str = importlib.metadata.version(pkg_name)
                except importlib.metadata.PackageNotFoundError:
                    # Direct import fallback
                    module = importlib.import_module(pkg_name)
                    installed_version_str = getattr(module, "__version__", None)
                    if not installed_version_str:
                        raise ImportError

                # Compare using packaging.version to handle complex semver tags correctly
                if Version(installed_version_str) > Version(constraint_version):
                    Logger.stdout(f"{pkg_name:<25} | {constraint_version:<20} | {installed_version_str:<20} (Newer!)")
                    found_newer = True

            except (ImportError, ValueError):
                # Handles if the package isn't installed in the environment or has bad semver
                Logger.alert2(f"{pkg_name:<25} | {constraint_version:<20} | [Not installed / Unreadable]")

        if not found_newer:
            Logger.success("\nAll installed packages perfectly match their lower '>=' boundaries.")

    def run(self) -> None:
        for loop in AskFor.LoopTillExit(message = f'Do you want to check more dependency version?'):
            loop.set_flag(self.check_dependency_version())

class CheckCodeIssues(DirectCall):
    """Check the code issues in the project code."""
    category = 'Codes'
    @staticmethod
    def _skip_path(path : Path , exempt_paths : list[Path] , exempt_names : list[str]) -> bool:
        if not path.is_file() or path.name in exempt_names:
            return True
        if exempt_paths:
            resolved = path.resolve()
            return any(resolved.is_relative_to(exempt_path) for exempt_path in exempt_paths)
        return False
    @classmethod
    def _check_future_annotations_existence(cls ,path : Path) -> bool:
        """Check future annotations existence."""
        if cls._skip_path(path , [] , ['__init__.py' , '__version__.py']):
            return True
        return 'from __future__ import annotations' in path.read_text()
    @classmethod
    def _check___all___existence(cls ,path : Path) -> bool:
        """Check __all__ existence."""
        exempt_paths = [
            PATH.main.joinpath('src' , 'shared' , 'numeric') ,
            PATH.main.joinpath('src' , 'proj' , 'core' , 'literals.py') ,
            PATH.main.joinpath('src' , 'proj' , 'core' , 'alias.py') ,
        ]
        if cls._skip_path(path , exempt_paths , ['__init__.py' , '__version__.py']):
            return True
        return '__all__' in path.read_text()
    @classmethod
    def _check_module_docstring_existence(cls , path : Path) -> bool:
        """Check module docstring existence."""
        if cls._skip_path(path , [] , ['__init__.py' , '__version__.py']):
            return True
        for line in path.read_text().split('\n'):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            return line.startswith('"""') or line.startswith("'''")
        return False

    @classmethod
    def _run_check(cls , checker : Callable[[Path], bool]) -> None:
        """Run the check."""
        Logger.note(f"{checker.__doc__}...")
        files = [file for file in PATH.main.joinpath('src').rglob('*.py') if not checker(file)]
        if files:
            [Logger.stdout(file , indent = 1) for file in files]
        else:
            Logger.success(f'No files found with the issue {checker.__doc__}.')

    @classmethod
    def _menu_for_checking(cls):
        checkers : list[Callable[[Path], bool]] = [getattr(cls, name) for name in dir(cls) if name.startswith('_check_')]
        options = [
            'All checks in one' , 
            'Run ruff pyright check' , 
            *[checker.__doc__ for checker in checkers] ,
            'Non Checker: Dependency Version Matching'
        ]
        option_help = {
            'All checks in one': 'Run every _check_* scanner plus ruff/pyright.',
            'Run ruff pyright check': 'Lint and type-check src/ and scripts/ only.',
            'Non Checker: Dependency Version Matching': 'Compare pyproject pins with installed package versions.',
        }
        option_help.update({
            checker.__doc__: checker.__doc__
            for checker in checkers
            if checker.__doc__
        })
        flag = AskFor.Options(
            options , confirm = False , multiple = False ,
            allow_back = False ,
            title = f'What code issues to check?',
            help_description='Static scans for style, typing, and project-specific code hygiene.',
            option_help=option_help,
        )
        if flag.result is None:
            return flag
        selection = options.index(flag.result)
        if selection == 0:
            for checker in checkers:
                cls._run_check(checker)
            RunRuffPyrightCheck.go()
        elif selection == 1:
            RunRuffPyrightCheck.go()
        elif selection <= len(checkers) + 1:
            checker = checkers[selection - 2]
            cls._run_check(checker)
        elif flag.result == 'Non Checker: Dependency Version Matching':
            CheckDependencyVersion.go()
        else:
            raise ValueError(f'Unexpected selection: {selection}.{flag.result}')
        return flag

    def run(self) -> None:
        for loop in AskFor.LoopTillExit(False):
            loop.set_flag(self._menu_for_checking())

