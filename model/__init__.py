"""The model of v0id-img: the config, the blocks of the trunk and their kernels. ``build_model`` takes a config path, YAML text, dict or ImgConfig.
Torch is imported lazily so the config alone works without it."""
from . import config as _config
from .config import ImgConfig, config_from_dict, config_to_dict, load_config, stored_config, train_section

__all__ = ['ImgConfig', 'build_model', 'config_from_dict', 'config_to_dict', 'load_config', 'stored_config', 'train_section', 'V0IDImg']


def build_model(source, radio_dim=None, **overrides):
    """radio_dim: D of C-RADIO when the config has ``radio: {dim: null}``."""
    from .model import V0IDImg
    return V0IDImg(load_config(source, **overrides), radio_dim=radio_dim)


def __getattr__(name):
    if name in ('V0IDImg', 'Prefix', 'Output'):
        from . import model
        return getattr(model, name)
    raise AttributeError(name)
