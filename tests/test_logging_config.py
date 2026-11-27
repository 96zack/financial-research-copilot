import logging
from unittest.mock import patch

import pytest

from financial_research_copilot.observability.logging_config import (
    configure_logging,
)


def test_configure_logging_default():
    with patch(
        "financial_research_copilot.observability.logging_config.logging.basicConfig"
    ) as mock_config:
        configure_logging()

    mock_config.assert_called_once_with(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def test_configure_logging_lowercase():
    with patch(
        "financial_research_copilot.observability.logging_config.logging.basicConfig"
    ) as mock_config:
        configure_logging("debug")

    mock_config.assert_called_once()
    assert mock_config.call_args.kwargs["level"] == logging.DEBUG


def test_configure_logging_invalid_level():
    with patch(
        "financial_research_copilot.observability.logging_config.logging.basicConfig"
    ) as mock_config:
        with pytest.raises(
            ValueError,
            match="Invalid logging level",
        ):
            configure_logging("INVALID")

    mock_config.assert_not_called()
