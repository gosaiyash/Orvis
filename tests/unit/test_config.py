import pytest
from pydantic import ValidationError
from orvis.core.config import Config

def test_config_defaults():
    # Should fail because PathsConfig requires some fields
    with pytest.raises(ValidationError):
        Config()
