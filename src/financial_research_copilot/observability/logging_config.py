import logging


def configure_logging(
    level: str = "INFO",
) -> None:
    """Configure application-wide logging."""

    # TODO 1: Normalize the level to uppercase.
    upper_level = level.upper()
    # TODO 2: Convert the string into a numeric
    # logging level.
    numeric_level = getattr(logging, upper_level, None)

    # TODO 3: Raise ValueError if the level is invalid.
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level}")

    # TODO 4: Call logging.basicConfig() with:
    # - the numeric logging level
    # - a format containing timestamp, severity,
    #   module name, and message
    # - datefmt="%Y-%m-%d %H:%M:%S"
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
