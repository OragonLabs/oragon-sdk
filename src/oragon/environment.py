import enum

from .config import config


class OragonEnvironment(enum.Enum):
    DEFAULT_SERVER = config.server
