import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


def calculate_backoff(
    retry_index: int,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: bool = True,
) -> float:
    """Calculate exponential backoff with optional full jitter."""

    # TODO 1: Validate retry_index >= 0.
    if not retry_index >= 0:
        raise ValueError("retry index should be positive")

    # TODO 2: Validate base_delay > 0.
    if not base_delay > 0:
        raise ValueError("base delay should be larger than 0")

    # TODO 3: Validate max_delay > 0.
    if not max_delay > 0:
        raise ValueError("max delay should be larger than 0")

    # TODO 4: Calculate exponential backoff,
    # capped at max_delay.
    backoff = min(max_delay, base_delay * 2**retry_index)

    # TODO 5: If jitter is enabled, return a random
    # value between 0 and the calculated backoff.
    # TODO 6: Otherwise, return the calculated backoff.
    if jitter:
        return random.uniform(0, backoff)

    return backoff


def execute_with_retry(
    operation: Callable[[], T],
    retryable_exceptions: tuple[type[Exception], ...],
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: bool = True,
    should_retry: Callable[[Exception], bool] | None = None,
) -> T:
    """Execute an operation with bounded retries."""

    # TODO 1: Validate max_attempts >= 1.
    # Also validate base_delay and max_delay.
    if max_attempts < 1:
        raise ValueError("max attempts should be at least 1")

    if base_delay <= 0:
        raise ValueError("base delay should be larger than 0")

    if max_delay <= 0:
        raise ValueError("max delay should be larger than 0")

    # TODO 2: Loop through the allowed attempts.
    for i in range(max_attempts):
        # TODO 3: Try executing operation().
        # Return its result immediately if successful.
        try:
            result = operation()

            if i > 0:
                logger.info("Operation succeeded after %d attempts", i + 1)
            # TODO 4: Catch only retryable_exceptions.
            return result
        except retryable_exceptions as error:
            # TODO 5: If this is the final attempt,
            # re-raise the original exception.
            if i == max_attempts - 1:
                logger.error(
                    "Retry budget exhausted after %d attempts with %s exception type",
                    i + 1,
                    type(error).__name__,
                )
                raise
            if should_retry is not None and not should_retry(error):
                raise

            # TODO 6: Calculate the backoff delay using
            # our existing calculate_backoff() function.
            delay = calculate_backoff(
                retry_index=i, base_delay=base_delay, max_delay=max_delay, jitter=jitter
            )

            # TODO 7: Sleep for the calculated delay
            # before proceeding to the next attempt.
            logger.warning(
                "Attempt %d/%d failed (%s). Retrying in %.2f seconds",
                i + 1,
                max_attempts,
                type(error).__name__,
                delay,
            )
            time.sleep(delay)

    # Optional defensive fallback:
    raise RuntimeError("Retry loop exited unexpectedly")
