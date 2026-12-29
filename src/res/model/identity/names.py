"""Parse model names and archive keys without importing model constructors."""
from __future__ import annotations

import json
from pathlib import Path
import re

from src.proj.bases.enums.research import ModuleType
from src.res.algo.registry import BOOST_MODULES, NN_MODULES

__all__ = [
    "split_digits_suffix",
    "split_st_prefix",
    "split_module_type_prefix",
    "split_full_name",
    "model_module_type",
    "check_null_module_type",
    "is_null_module_type",
    "search_existing_models",
    "available_model_directories",
    "schedule_reference",
]


def split_digits_suffix(text: str) -> tuple[str, str]:
    """Separate an optional trailing @index from a model name."""
    match = re.search(r"\@(\d+)$", text)
    if match:
        return text[: match.start()], match.group(1)
    return text, ""


def split_st_prefix(text: str) -> tuple[str, str]:
    """Separate the optional st@ prefix used for short tests."""
    match = re.match(r"^(st)\@(.*)$", text)
    if match:
        return match.group(1), match.group(2)
    return "", text


def split_module_type_prefix(text: str) -> tuple[ModuleType, str]:
    """Resolve the module type from a prefix, registry entry or model folder."""
    match = re.match(r"^(nn|boost|db|factor|linear)\@(.*)$", text)
    if match:
        module_type = match.group(1)
        remain: str = match.group(2)
        assert module_type in ["nn", "boost", "factor", "linear"], (
            f"Invalid module type [{module_type}]"
        )
    else:
        module_name = text.split("@")[0]
        module_type = model_module_type(module_name)
        if module_type == "":
            module_type, remain = search_existing_models(text)
        else:
            remain = text
    return ModuleType(module_type), remain


def split_full_name(text: str) -> tuple[str, ModuleType, str, str, str]:
    """
    split a full model name into (st , module_type , module_name , model_name , index)
    """
    if not text:
        return "", ModuleType.INVALID, "", "", ""
    try:
        st, remain = split_st_prefix(text)
        module_type, remain = split_module_type_prefix(remain)
        if module_type == "linear":
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", remain):
                raise ValueError("Expected linear@schedule_name")
            return st, ModuleType.LINEAR, "linear", remain, ""
        remain, model_name_index = split_digits_suffix(remain)
        if "@" in remain:
            module_name, model_clean_name = remain.split("@", 1)
        else:
            assert is_null_module_type(module_type), (
                f"Invalid module type [{module_type}] when module_name/model_clean_name is {remain}"
            )
            module_name = remain
            model_clean_name = remain
        if is_null_module_type(module_type):
            assert module_name == model_clean_name, (
                f"module_name {module_name} and model_clean_name {model_clean_name} are not the same for {text} as a {module_type} model"
            )
            assert model_name_index == "", (
                f"model_name_index {model_name_index} is not empty for {text} as a {module_type} model"
            )
    except ValueError as e:
        raise ValueError(f"Failed to split full name [{text}] : {e}")
    return st, module_type, module_name, model_clean_name, model_name_index


def model_module_type(module_name: str, *, lookup_factor: bool = True) -> ModuleType:
    """Allow bare factor names unless the caller already knows this is a trainable model."""
    if module_name in ModuleType:
        return ModuleType(module_name)
    elif "@" in module_name:
        match = re.match(r"^(nn|boost|db|factor|linear)\@(.*)$", module_name)
        assert match, f"Invalid module type for [{module_name}]"
        module_type, module_name = match.group(1), match.group(2)
        return ModuleType(module_type)
    else:
        if module_name in BOOST_MODULES:
            return ModuleType.BOOST
        if module_name in NN_MODULES:
            return ModuleType.NN
        return check_null_module_type(module_name) if lookup_factor else ModuleType.INVALID


def check_null_module_type(module_name: str) -> ModuleType:
    """detect module type from module_name if it is not a valid nn / boost type. If one is both, return factor first"""
    if module_name == "factor" or module_name.startswith("factor@"):
        return ModuleType.FACTOR
    from src.res.factor.calculator.factor_calc import FactorCalculator

    if module_name in FactorCalculator.all_factors():
        return ModuleType.FACTOR
    else:
        return ModuleType.INVALID


def is_null_module_type(module_type: str) -> bool:
    """check if module_name is a valid null module type"""
    return module_type in ["factor"]


def search_existing_models(model_name: str) -> tuple[ModuleType, str]:
    """Find a saved model directory for a name without a module prefix."""
    from src.proj.env.path import PATH

    for model in PATH.model_nn.glob(f"*{model_name}"):
        if model.is_dir() and not model.name.startswith("."):
            return ModuleType.NN, model.name
    for model in PATH.model_boost.glob(f"*{model_name}"):
        if model.is_dir() and not model.name.startswith("."):
            return ModuleType.BOOST, model.name
    if (PATH.model_linear / model_name).is_dir():
        return ModuleType.LINEAR, model_name
    raise ValueError(f"Cannot find existing model for [{model_name}]")


def schedule_reference(folder: Path, default: str | None = None) -> str | None:
    """Read the schedule bound to a model folder, including its legacy metadata location."""
    from src.shared.model_provenance import metadata_path

    marker = metadata_path(folder, 'schedule_source.json')
    return json.loads(marker.read_text())['reference'] if marker.is_file() else default


def available_model_directories() -> list[str]:
    """List saved model directories whose schedules remain selectable."""
    from src.proj.env.path import PATH
    from src.proj.env.schedules import is_linear_schedule

    models : list[str] = []
    for root in [PATH.model_nn , PATH.model_boost , PATH.model_st, PATH.model_linear]:
        for model in root.glob("*"):
            if model.is_dir() and not model.name.startswith('.'):
                linear_name = (model.name if root == PATH.model_linear else
                               model.name.removeprefix('linear@') if root == PATH.model_st and model.name.startswith('linear@') else None)
                if linear_name is not None:
                    reference = schedule_reference(model, linear_name)
                    if not is_linear_schedule(reference):
                        continue
                models.append(f'{root.name}/{model.name}')
    return models
