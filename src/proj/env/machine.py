"""Machine identity, OS, secrets, and config loading for the current host."""
from __future__ import annotations
import os , pytz , yaml , json

from pathlib import Path
from typing import Any , Literal , TypeAlias
from tzlocal import get_localzone

from src.shared.project_root import checkout_python, find_project_root
from src.shared.machine_config import resolve_machine_profile

__all__ = ['MACHINE']

SystemName : TypeAlias = Literal['linux' , 'windows' , 'macos']

def get_project_root() -> Path:
    """Locate the checkout containing the machine configuration code."""
    return find_project_root(__file__)


MAIN_PATH = get_project_root()
SECRET_PATH = MAIN_PATH.joinpath('.secret')
CONFIG_PATH = MAIN_PATH.joinpath('configs')
DFDATA_PATH = MAIN_PATH.joinpath('.resources/default_data')

def _load_config_file(path: Path) -> dict:
    """Load the config file from the path , yaml or json"""
    for suffix in ('.yaml' , '.json'):
        # yaml or json file, yaml first
        if (path := path.with_suffix(suffix)).exists():
            break
    else:
        raise FileNotFoundError(f'{path} does not exist')
    
    with open(path  , encoding='utf-8') as f:
        if path.suffix == '.yaml':
            content = yaml.safe_load(f)
        elif path.suffix == '.json':
            content = json.load(f)
        else:
            raise ValueError(f'{path} is not a yaml or json file')
    return content

def _get_system_name() -> SystemName:
    """Normalize OS name to ``linux`` or ``windows`` or ``macos``.

    Returns:
        Short platform tag used for ``MACHINE.system_name``.

    Raises:
        ValueError: If the platform is not supported.
    """
    import platform
    system_name = platform.system()
    if system_name == 'Linux' and os.name == 'posix':
        return 'linux'
    elif system_name == 'Windows':
        return 'windows'
    elif system_name == 'Darwin':
        return 'macos'
    else:
        raise ValueError(f'Unsupported system name: {system_name}')

class _MissingConfElement:
    """Missing config element"""

class ConfFileLazyLoader:
    """Lazy loader for config files"""
    _root_path : Path
    _missing_mark : str = 'missing_key'
    def __init__(self, name: str , root_path: Path):
        self._name = name
        self._root_path = root_path
        self._contents : dict[str, Any] = {}

    @property
    def name(self) -> str:
        return self._name

    def __call__(self, main_key: str , sub_key: str | None = None , **kwargs) -> Any:
        return self.get(main_key, sub_key, **kwargs)

    def get(self, main_key: str , sub_key: str | None = None , **kwargs) -> Any:
        """
        Get the content of the config file by the main key and sub key
        will lazy load the content of main_key if not loaded yet
        """
        content = self._get_content(main_key)
        if not sub_key:
            return content
        if sub_key in content:
            content = content[sub_key]
        else:
            for arg in sub_key.split('/'):
                if isinstance(content, dict) and arg not in content:
                    content = _MissingConfElement()
                    break
                elif isinstance(content, dict):
                    content = content[arg]
                else:
                    raise ValueError(f'{self.name} {content} is not a dict , cannot get {arg} from sub_key {sub_key}')
            self._set_content(main_key, sub_key, content)
        
        if isinstance(content, _MissingConfElement):
            return kwargs['default']
        else:
            return content

    def _get_content(self, key: str) -> dict:
        """Load all ``.yaml`` / ``.json`` files under ``root_path`` into a stem-keyed dict.

        Returns:
            Mapping of filename stem to parsed content (dict/list/scalar per file).

        Raises:
            ValueError: If a non-file entry exists under ``root_path``.
            AssertionError: If a file is not YAML or JSON.
        """
        if key not in self._contents:
            path = self._root_path.joinpath(*key.split('/'))
            self._contents[key] = _load_config_file(path)
        return self._contents[key]

    def _set_content(self, key: str, sub_key: str , value: Any) -> None:
        """Set the content of the config file by the main key and sub key"""
        assert sub_key , 'sub_key cannot be empty'
        assert key in self._contents, f'{key} does not exist in {self.name}'
        assert sub_key not in self._contents[key], f'{sub_key} already exists in {key}'
        self._contents[key][sub_key] = value

class MACHINE:
    """
    Machine setting for the project
    name : str , machine_name
    system_name : str , system name
    server : bool , is this machine a server
    main_path : str , main_path of the project
    python_path : str , python_path
    mosek_lic_path : str | None , mosek license path
    updatable : bool , updatable
    emailable : bool , emailable

    belong_to_hfm : bool , belong to HFM
    belong_to_jinmeng : bool , belong to Jinmeng
    hfm_factor_dir : Path | None , HFM factor directory

    platform_server : bool , is this machine a platform server
    platform_reserve : bool , is this machine a platform reserved
    platform_coding : bool , is this machine a platform coding

    """
    setting = resolve_machine_profile(SECRET_PATH)
    name = setting.name
    system_name : SystemName = _get_system_name()
    
    main_path = MAIN_PATH
    secret = ConfFileLazyLoader('Secret' , SECRET_PATH)
    config = ConfFileLazyLoader('Config' , CONFIG_PATH)
    dfdata = ConfFileLazyLoader('DefaultData' , DFDATA_PATH)
    production_path = Path(setting.main_path).resolve()
    
    cuda_server = setting.cuda_server
    python_path = Path(checkout_python(main_path))
    share_folder = Path(setting.share_folder) if setting.share_folder else None
    mosek_lic_path = Path(setting.mosek_lic_path) if setting.mosek_lic_path else None
    updatable = setting.updatable
    emailable = setting.emailable
    nickname = setting.nickname

    belong_to_hfm = setting.belong_to_hfm
    belong_to_jinmeng = setting.belong_to_jinmeng
    hfm_factor_dir = setting.hfm_factor_dir

    is_linux = system_name == 'linux'
    is_windows = system_name == 'windows'
    is_macos = system_name == 'macos'
    
    platform_server = name == 'mengkjin-server'
    platform_coding = is_macos

    cpu_count = os.cpu_count() or 1
    max_workers = 40 if platform_server else cpu_count

    timezone = get_localzone()
    utc8 = str(timezone) == str(pytz.timezone('Asia/Shanghai') )
    
    assert main_path.exists() , f'main_path not exists: {main_path}'
    assert Path(__file__).is_relative_to(main_path) , f'{__file__} is not in {main_path}'
    assert python_path , f'python_path not set for {name}'

    @classmethod
    def info(cls, *, include_device: bool = True) -> dict[str, Any]:
        """return the machine info list"""
        return {
            'Machine Name' : cls.name, 
            'Is Server' : cls.cuda_server, 
            'System' : cls.system_name, 
            'Timezone' : cls.timezone,
            'Main Path' : cls.main_path, 
            'Python Path' : cls.python_path,
            **({'Best Device': cls.best_device()} if include_device else {}),
        }

    @classmethod
    def best_device(cls):
        """Get the best device for the machine: CUDA, MPS, or CPU"""
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0).upper()
        elif torch.mps.is_available():
            return 'MPS'
        else:
            return 'CPU'

    @classmethod
    def machine_main_path(cls , machine_name : str) -> Path:
        """Get the main path at another machine"""
        return Path(cls.secret.get('machines' , f'{machine_name}/main_path'))

    @classmethod
    def preference(cls, key: str , sub_key: str | None = None , **kwargs) -> Any:
        """Get the preference content of the config file by the main key and sub key"""
        return cls.config.get(f'preference/{key}' , sub_key, **kwargs)
