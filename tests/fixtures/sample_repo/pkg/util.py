import os

CONFIG_DIR = os.path.expanduser("~/.sample")


def config_path(name):
    return os.path.join(CONFIG_DIR, name)
