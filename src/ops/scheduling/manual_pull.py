"""Manual Git clear-pull shared by the terminal and the deferred installer."""
from __future__ import annotations

from pathlib import Path
import subprocess

from src.proj import Base, Logger, MACHINE, PATH

__all__ = ['ManualPull']


class ManualPull:
    """Check the advertised upstream and retain the manual operator's checkout policy."""

    def __init__(self, verbose_level: Base.lit._0_3 = 1):
        self.verbose_level = verbose_level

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
            from src.ops.scheduling.process_contracts import check_transition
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
