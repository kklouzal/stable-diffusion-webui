from contextlib import contextmanager

from modules import fifo_lock

# Guards the picture model, shared.state and the settings: held by a picture generation and by everything that changes them.
queue_lock = fifo_lock.FIFOLock()
# The turn on the GPU for long work: pictures and videos (modules/video) get it in the order they came. A video holds only
# this one, so that settings can be changed meanwhile, unless a picture waits for it: that holds queue_lock already.
# Taken after queue_lock where both are held.
gpu_lock = fifo_lock.FIFOLock()


@contextmanager
def gpu_turn(on_wait):
    """Holds gpu_lock; calls on_wait() first when it is not free."""
    if not gpu_lock.acquire(blocking=False):
        on_wait()
        gpu_lock.acquire()
    try:
        yield
    finally:
        gpu_lock.release()


def wrap_queued_call(func):
    def f(*args, **kwargs):
        with queue_lock:
            res = func(*args, **kwargs)

        return res

    return f
