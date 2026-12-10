import tomllib
import os
import torch


def import_config(toml_path:str = "config.toml") -> dict: 
    """Load and parse a TOML configuration file into a dictionary.

    Implemented by: Gabriel Estévez Meyer
    """
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    return data


def return_device() -> str: 
    """Return the compute device name from the DEVICE environment variable.

    Implemented by: Gabriel Estévez Meyer
    """
    return os.getenv("DEVICE")


def load_pth(configs:dict,pth_path:str):
    """Instantiate a model from configuration and load its saved state dictionary weights.

    Implemented by: Gabriel Estévez Meyer
    """
    from src.training.training import get_model

    model = get_model(configs["model"])
    state_dict = torch.load(pth_path, weights_only=True)
    model.load_state_dict(state_dict)
    return model
