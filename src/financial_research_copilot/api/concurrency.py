from collections.abc import Iterator
from contextlib import contextmanager
from threading import BoundedSemaphore

from fastapi import HTTPException

MAX_CONCURRENT_REQUESTS = 2

request_semaphore = BoundedSemaphore(
    value=MAX_CONCURRENT_REQUESTS,
)


@contextmanager
def acquire_request_slot() -> Iterator[None]:
    acquired = request_semaphore.acquire(blocking=False)
    if not acquired:
        raise HTTPException(
            status_code=503,
            detail="Server is busy. Please retry later.",
            headers={"Retry-After": "1"},
        )

    try:
        yield
    finally:
        request_semaphore.release()
