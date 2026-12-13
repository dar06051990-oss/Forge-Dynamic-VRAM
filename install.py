"""Forge's standard extension installer; runs before torch initialization."""
from manage import install

if __name__ == '__main__':
    install(quiet=True)
