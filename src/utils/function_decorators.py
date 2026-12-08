import time
from functools import wraps
from threading import Thread, Event
from selenium.common.exceptions import TimeoutException, WebDriverException

def timed_callback_decorator(callback: callable = print, interval_minutes=5):
    """
    Function decorator that times the wrapped function and executes a callback periodically.

    Parameters
    ----------
    callback : Callable
        A callback function to be executed periodically to report status. The callback should accept a single string argument for the message.

    interval_minutes : int, optional
        The time interval in minutes between consecutive executions of the callback function. Defaults to 1 minute.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Variable to stop the callback thread
            stop_event = Event()

            def report_status():
                # Save the start time and initialize timing variables
                start_time_local = time.time()
                last_callback_time = start_time_local
                current_interval = interval_minutes  # Start with the initial interval

                # Periodically calls the callback with increasing intervals
                while not stop_event.is_set():
                    current_time = time.time()
                    # Check if the current interval has elapsed since the last callback
                    if current_time >= last_callback_time + (current_interval * 60):
                        elapsed_time = current_time - start_time_local

                        # Invoke callback with a status message
                        if not stop_event.is_set():
                            callback(
                                f"Function `{func.__name__}` running for {elapsed_time / 60:.2f} minutes... (next check in {current_interval * 2} minutes)")

                        # Update the last callback time
                        last_callback_time = current_time

                        # Increase the interval by the current interval (exponential growth)
                        current_interval += current_interval

                    # Small sleep to prevent busy waiting
                    time.sleep(1)

            # Start the thread that handles periodic callback execution
            status_thread = Thread(target=report_status, daemon=True)
            status_thread.start()

            try:
                # Execute the main function
                result = func(*args, **kwargs)
            finally:
                # Stop the status thread after the function finishes
                stop_event.set()
                status_thread.join()
            return result

        return wrapper

    return decorator


def retry_decorator(exceptions=(ValueError, AttributeError, IndexError, WebDriverException, TypeError, KeyError),
                    on_error_callback: callable = print,
                    retries: int = 2, delay: int = 1):
    """
    Creates a decorator to automatically retry a function upon encountering specified exceptions.

    Parameters
    ----------
    exceptions : tuple, optional
        Exceptions to catch for retrying the function, by default (ValueError, AttributeError, IndexError).
    on_error_callback : callable, optional
        A callback function that receives error messages when an exception occurs, by default None.
    retries : int, optional
        The maximum number of retry attempts before raising the exception, by default 3.
    delay : int, optional
        The delay in seconds between retry attempts, by default 1.

    Returns
    -------
    callable
        A decorator that wraps the specified function with retry logic.
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            attempts = 0
            while attempts < retries:
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    attempts += 1
                    error_message = f"Starting re-try {attempts}/{retries} because of error: {str(e)}"
                    on_error_callback(error_message)

                    if attempts >= retries:
                        raise  # Re-raise the exception after max retries
                    time.sleep(delay)  # Optional delay between retries

        return wrapper

    return decorator

class WallClockExceeded(TimeoutException):
    """ A call ran past its hard wall-clock cap. A selenium TimeoutException so existing ``except WebDriverException``
    handlers (e.g. predict_and_trade's "Failed to fetch data from wikifolio.com") treat it as a failed fetch. """


def run_with_wall_clock_cap(func: callable, seconds: float, label: str = "call"):
    """
    Run ``func()`` in a daemon worker thread and wait at most ``seconds``; raise :class:`WallClockExceeded` if it is
    still running. Backstop for browser automation: a hung chromedriver must never block the 16:59 chain (2026-12-07:
    an unbounded login held ``predict_and_trade`` for 60 min). The abandoned worker is not killed (Python cannot);
    it is a daemon thread and any per-command timeout inside ``func`` ends it eventually. Exceptions raised by
    ``func`` propagate unchanged.
    """
    box = {}

    def _run():
        try:
            box['value'] = func()
        except BaseException as e:      # propagate to the caller thread
            box['error'] = e

    worker = Thread(target=_run, name=f"cap-{label}", daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise WallClockExceeded(f"{label} exceeded its {seconds:.0f} s wall-clock cap")
    if 'error' in box:
        raise box['error']
    return box.get('value')


def wall_clock_cap_decorator(seconds: float):
    """ Decorator form of :func:`run_with_wall_clock_cap`. Place it OUTSIDE ``retry_decorator`` so a cap hit is not retried. """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            return run_with_wall_clock_cap(lambda: func(*args, **kwargs), seconds, func.__name__)
        return wrapper
    return decorator
