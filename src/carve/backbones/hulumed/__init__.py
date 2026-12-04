from .method_config import SUPPORTED_HULUMED_METHODS, load_hulumed_runtime_config, resolve_hulumed_method_kwargs
from .wrapper import HuluMedWrapper


def load_hulumed_model(args):
    return HuluMedWrapper(args.model_path, args)


__all__ = [
    "HuluMedWrapper",
    "SUPPORTED_HULUMED_METHODS",
    "load_hulumed_model",
    "load_hulumed_runtime_config",
    "resolve_hulumed_method_kwargs",
]
