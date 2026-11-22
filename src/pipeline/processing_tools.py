import json
import multiprocessing
import os
from ctypes import c_char
from datetime import datetime, timedelta
from pathlib import Path
from src.utils.file_management import TxtConfig

class RobustEventManager:
    """ Triggers events and safely waits for triggers while preventing deadlocks through timeouts. """
    def __init__(self):
        self.event = multiprocessing.Event()
        self.lock = multiprocessing.Lock()
        self.trigger_count = multiprocessing.Value('i', 0)

    def set(self):
        with self.lock:
            self.trigger_count.value += 1
            self.event.set()

    def is_set(self):
        return self.event.is_set()

    def wait(self, timeout=None):
        initial_count = self.trigger_count.value

        if timeout is None:
            # Wait indefinitely
            while True:
                if self.event.wait(timeout=1):  # Short timeout for checks
                    with self.lock:
                        if self.trigger_count.value > initial_count:
                            return True
        else:
            # Wait with timeout
            while timeout > 0:
                if self.event.wait(timeout=min(1, timeout)):  # Short timeout for checks
                    with self.lock:
                        if self.trigger_count.value > initial_count:
                            return True
                timeout -= 1
                if timeout <= 0:
                    return False
            return False

    def clear(self):
        with self.lock:
            self.event.clear()
            self.trigger_count.value = 0


class FortifiedSharedMemory:
    """ Defines two shared memory strings with locks and two robust events with proper timeout conditions. """
    def __init__(self, str_len=3000):
        self.str_len = str_len
        self.shared_input_str = multiprocessing.Array(c_char, str_len)
        self.shared_output_str = multiprocessing.Array(c_char, str_len)

        # Dedicated locks for each shared resource
        self.input_lock = multiprocessing.Lock()
        self.output_lock = multiprocessing.Lock()

        # Enhanced event management
        self.chatbot_input_event = RobustEventManager()
        self.response_ready_event = RobustEventManager()

        # Initialize shared strings safely
        with self.input_lock:
            self.shared_input_str.value = b"\x00" * str_len
        with self.output_lock:
            self.shared_output_str.value = b"\x00" * str_len


def check_schedule(function_schedule: dict[callable, list[int]], was_executed: list[bool], now: datetime = None) -> (bool, callable, list[bool]):
    """
    Check which scheduled function should be executed based on the current time.

    Parameters
    ----------
    function_schedule : dict of {callable: list of int, list[int], or None}
        A dictionary mapping functions to their schedule parameters. Each schedule is a list
        of four elements specifying [day, weekday, hour, minute]. Each element can be:
            - an int representing the specific time unit,
            - a list of ints for multiple allowed values,
            - or None if that unit should be ignored in the schedule.
        The time units correspond to:
            - day: day of the month (1-31),
            - weekday: day of the week (0=Monday to 6=Sunday),
            - hour: hour of the day (0-23),
            - minute: minute of the hour (0-59).

    was_executed : list of bool
        A list indicating whether each function in `function_schedule` was already executed
        in the current scheduled time slot. This prevents repeated execution within the same slot.

    Returns
    -------
    tuple of (bool, callable or None, list of bool)
        A tuple containing:
            - bool: True if a function is to be executed now, False otherwise.
            - callable or None: The function to execute if any, else None.
            - list of bool: Updated execution status list reflecting which functions were executed.

    Notes
    -----
    - Only the first function matching the current schedule and not previously executed will be returned.
    - The execution flags in `was_executed` are updated to reflect new executions and reset based on time transitions.
    - Please call this function in a loop while reusing its returns as new arguments.
    """
    now = now or datetime.now()  # injectable for tests (FINDINGS_LEDGER.md #75)
    func_to_be_executed = None

    def _unit_matches(scheduled, current) -> bool:
        """ None = wildcard; a list = any-of; a scalar = exact. """
        if scheduled is None:
            return True
        if isinstance(scheduled, list):
            return current in scheduled
        return current == scheduled

    for func_ind, (func, schedule) in enumerate(function_schedule.items()):
        day, weekday, hour, minute = schedule

        # Does *now* fall inside this function's scheduled slot? (purely a time question --
        # deliberately independent of was_executed, unlike the previous implementation)
        matches_now = (_unit_matches(day, now.day) and _unit_matches(weekday, now.weekday())
                       and _unit_matches(hour, now.hour) and _unit_matches(minute, now.minute))

        # `was_executed` exists only to prevent re-running within the SAME slot (the scheduler polls
        # far faster than once per minute). So it should be True exactly while we are still inside a
        # slot that already ran, and False as soon as we leave it.
        #
        # It used to be reset by checking "is it now one time-unit AFTER the scheduled value"
        # (e.g. `now.minute - 1 == minute`). That is unreachable at every wraparound boundary --
        # for minute=59 it requires now.minute == 60, which never happens -- so such a function was
        # permanently locked out after its first execution, for the whole lifetime of the process.
        # `predict_and_trade` is scheduled at exactly 16:59, i.e. it ran ONCE per process start and
        # then never again; verified 2026-08-03 by simulating two weekdays minute-by-minute (it fired
        # 1x instead of 2x, while a minute=15 sibling correctly fired 2x). Same latent trap existed
        # for hour=23, weekday=6 and day=31.
        if not matches_now:
            was_executed[func_ind] = False
            continue

        # Inside the slot: run it if it hasn't run yet in this slot. Only ONE function is dispatched
        # per call (the caller loops), and only the dispatched one is marked -- previously every
        # simultaneously-matching function was marked executed while just one of them was returned,
        # silently skipping the others.
        if not was_executed[func_ind] and func_to_be_executed is None:
            func_to_be_executed = func
            was_executed[func_ind] = True

    # return all working memory and func to be executed:
    return (func_to_be_executed is not None), func_to_be_executed, was_executed


class SlotRunLedger:
    """
    Persisted record of the last scheduled slot each function was DISPATCHED for. It makes
    `check_schedule_with_catchup` idempotent per slot across polls, process restarts and catch-ups
    (FINDINGS_LEDGER.md #75).

    A JSON file ``{function_name: "YYYY-MM-DD HH:MM"}`` (the slot's datetime), written atomically
    (tmp + os.replace) BEFORE the function runs. A crash mid-run therefore never re-runs the slot.
    "Never double-send" wins over "always deliver".

    Failure handling (reviewer R2, 2026-11-22). This class never raises on I/O:
      - Read failure (missing file on first start, or corrupt/evicted/OSError): seeded like a first start,
        i.e. every slot that has already passed today counts as dispatched, so a bad file can never trigger
        a catch-up storm or a double-send. A read failure other than "no file" also calls `alert`.
      - Write failure: the state stays in memory (so this process still never double-dispatches) and
        `alert` is called once per failure streak.

    Parameters
    ----------
    path : path-like
    function_schedule : dict, optional
        Needed for seeding; without it a failed read yields an empty ledger.
    now : datetime, optional
    alert : callable(str), optional
        Receives a one-line description of an I/O problem. Exceptions from it are swallowed.
    """

    def __init__(self, path, function_schedule: dict = None, now: datetime = None, alert=None):
        self.path = Path(path)
        self._alert = alert
        self._last = {}
        self._write_failing = False
        self.read_error = None
        exists = False
        try:
            exists = self.path.exists()
            if exists:
                with open(self.path, encoding="utf-8") as f:
                    loaded = json.load(f)
                if not isinstance(loaded, dict):
                    raise ValueError(f"expected a JSON object, got {type(loaded).__name__}")
                self._last = {str(k): str(v) for k, v in loaded.items()}
        except (OSError, ValueError) as e:     # JSONDecodeError is a ValueError
            exists = False
            self._last = {}
            self.read_error = e
            self._notify(f"slot ledger {self.path.name} unreadable ({e!r}); seeding as on a first start "
                         f"(no catch-up until tomorrow's slots)")
        if not exists and function_schedule is not None:
            now = now or datetime.now()
            for func, schedule in function_schedule.items():
                slot = todays_slot(schedule, now)
                if slot is not None and slot <= now:
                    self._last[func.__name__] = slot.strftime("%Y-%m-%d %H:%M")
            self._write()

    def _notify(self, text: str) -> None:
        if self._alert is not None:
            try:
                self._alert(text)
            except Exception:
                pass

    def already_dispatched(self, name: str, slot: datetime) -> bool:
        last = self._last.get(name)
        return last is not None and last >= slot.strftime("%Y-%m-%d %H:%M")

    def mark_dispatched(self, name: str, slot: datetime) -> None:
        self._last[name] = slot.strftime("%Y-%m-%d %H:%M")   # memory first: survives a failed write
        self._write()

    def _write(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._last, f, indent=1, sort_keys=True)
            os.replace(tmp, self.path)
            self._write_failing = False
        except OSError as e:
            if not self._write_failing:
                self._notify(f"slot ledger {self.path.name} not writable ({e!r}); keeping state in memory, "
                             f"a restart will not remember today's runs")
            self._write_failing = True


def _matches(scheduled, current) -> bool:
    if scheduled is None:
        return True
    if isinstance(scheduled, list):
        return current in scheduled
    return current == scheduled


def todays_slot(schedule: list, now: datetime):
    """
    Today's slot datetime for a ``[day, weekday, hour, minute]`` schedule, or None if the schedule
    has no slot today. Only defined for a scalar hour and minute (every production entry). Lists or
    None in hour/minute return None, and those entries use the legacy exact-match path.
    """
    day, weekday, hour, minute = schedule
    if not isinstance(hour, int) or not isinstance(minute, int):
        return None
    if not (_matches(day, now.day) and _matches(weekday, now.weekday())):
        return None
    return now.replace(hour=hour, minute=minute, second=0, microsecond=0)


def check_schedule_with_catchup(function_schedule: dict, was_executed: list, ledger: SlotRunLedger,
                                catch_up_windows: dict = None, now: datetime = None):
    """
    `check_schedule` plus catch-up of missed slots (FINDINGS_LEDGER.md #75).

    With the old exact-minute match, a slot was lost silently whenever the process didn't poll
    during that minute: Mac asleep, or the scheduler blocked by a long-running function. Here, a
    function with a scalar hour/minute is due if today's slot has passed, ``now < slot + window``,
    and the ledger has not recorded it. The window comes from ``catch_up_windows[func]`` (a
    timedelta) and defaults to one minute, which reproduces the old exact-minute behaviour. If
    several are due, the EARLIEST slot is dispatched first (so ensure_leverage_coverage ->
    update_portfolio -> predict_and_trade keep their order). The ledger is marked before returning,
    so each slot is dispatched at most once per day.

    Schedules with a list/None hour or minute fall back to `check_schedule` unchanged.

    Returns
    -------
    (bool, callable or None, list of bool, datetime or None)
        As `check_schedule`, plus the dispatched slot's datetime (None for the legacy path). The caller
        can tell a catch-up from an on-time run with ``now - slot > 1 minute``.
    """
    now = now or datetime.now()
    catch_up_windows = catch_up_windows or {}
    one_minute = timedelta(minutes=1)

    due = []
    legacy = {}
    for func, schedule in function_schedule.items():
        day, weekday, hour, minute = schedule
        if not isinstance(hour, int) or not isinstance(minute, int):
            legacy[func] = schedule
            continue
        slot = todays_slot(schedule, now)
        if slot is None or now < slot:
            continue
        window = max(catch_up_windows.get(func, one_minute), one_minute)
        if now >= slot + window:
            continue
        if ledger.already_dispatched(func.__name__, slot):
            continue
        due.append((slot, func))

    if due:
        slot, func = min(due, key=lambda t: t[0])
        ledger.mark_dispatched(func.__name__, slot)
        return True, func, was_executed, slot

    if legacy:
        # legacy entries keep their own was_executed slots, indexed in the FULL schedule's order
        names = list(function_schedule)
        sub_flags = [was_executed[names.index(f)] for f in legacy]
        execute, func, sub_flags = check_schedule(legacy, sub_flags, now=now)
        for f, flag in zip(legacy, sub_flags):
            was_executed[names.index(f)] = flag
        return execute, func, was_executed, None

    return False, None, was_executed, None


def check_schedule_diary(schedule_diary_manager: TxtConfig, function_schedule: dict, verbose: bool = False,
                         callback=print):
    """
    Check the last execution of each function based on the last execution time and the provided schedule.
    Updates:
    - Uses timestamps for comparison instead of component-wise checks.
    - For each function, calculates the next expected execution datetime after the last execution.
    - Determines if a scheduled run was missed based on 'now > next_expected_time' logic.
    """
    temp_dict = {}

    for function, expected_schedule in function_schedule.items():
        function_name = function.__name__

        if function_name in schedule_diary_manager.settings_dict:
            # Get last execution timestamp (should be in [day, weekday, hour, minute])
            last_execution = schedule_diary_manager.get_as_type(function_name, 'float_list')
            last_exec_dt = datetime(
                year=datetime.now().year,  # Assuming current year
                month=datetime.now().month if int(last_execution[0]) < datetime.now().day else datetime.now().month - 1,  # no month defined in diary
                day=int(last_execution[0]),
                hour=int(last_execution[2]),
                minute=int(last_execution[3])
            )

            now = datetime.now()

            # compute next expected timestamp
            def next_expected_time(after_dt, schedule):
                # schedule: [MONATSTAG, WOCHENTAG, STUNDE, MINUTE] -> einzelne Werte oder Listen, mind. Eines von MONATSTAG/WOCHENTAG definiert, beide None bedeutet tägliche Ausführung
                # derive possible next expected dates after today:
                candidates = []

                # first step: derive expected possible candidate days (month_day, week_day, or daily)
                # month-day overwrites weekday (is checked first)
                if schedule[0] is not None:
                    # Monatstage können Einzelwert oder Liste sein
                    days = [schedule[0]] if not isinstance(schedule[0], list) else schedule[0]
                    # Suche zukünftigen Tag im selben/dem nächsten Monat
                    for delta_month in range(2):  # maximal einen Monat voraus prüfen
                        next_month = (after_dt.month + delta_month - 1) % 12 + 1
                        next_year = after_dt.year + ((after_dt.month + delta_month - 1) // 12)
                        for d in days:
                            try:
                                t = datetime(next_year, next_month, d, 0, 0)
                                if t > after_dt:
                                    candidates.append(t)
                            except (ValueError, OverflowError):
                                continue  # skip feasibility errors (z.B. 31.2.)
                elif schedule[1] is not None:
                    # Wochentag(e): Einzelwert oder Liste [0=mo,...,6=so]
                    wdays = [schedule[1]] if not isinstance(schedule[1], list) else schedule[1]
                    for weekday in wdays:
                        for delta_days in range(1, 8):  # maximal eine Woche voraus prüfen
                            t = after_dt + timedelta(days=delta_days)
                            if t.weekday() == weekday:
                                candidates.append(datetime(t.year, t.month, t.day, 0, 0))
                else:
                    # tägliche Ausführung, nimm einfach nächsten Tag
                    t = after_dt + timedelta(days=1)
                    candidates.append(datetime(t.year, t.month, t.day, 0, 0))

                # second step: find possible hours for candidate day
                final_candidates = []
                for cand in candidates:
                    hours = [schedule[2]] if (schedule[2] is not None and not isinstance(schedule[2], list)) else (
                        schedule[2] if schedule[2] else list(range(24)))
                    minutes = [schedule[3]] if (schedule[3] is not None and not isinstance(schedule[3], list)) else (
                        schedule[3] if schedule[3] else [0])

                    for h in hours:
                        for m in minutes:
                            dt = cand.replace(hour=h, minute=m)
                            if dt > after_dt:
                                final_candidates.append(dt)

                if final_candidates:
                    return min(final_candidates)
                else:
                    # Wenn kein Kandidat gefunden, prüfe nächsten Tag wieder...
                    return now + timedelta(days=365 * 5)  # unrealistisch weit in Zukunft, d.h. "keine nächste erwartet"

            next_dt = next_expected_time(last_exec_dt, expected_schedule)
            now = datetime.now()
            missed_exec = now > next_dt

            # status message:
            weekday_dict = {0: "monday", 1: "tuesday", 2: "wednesday", 3: "thursday", 4: "friday", 5: "saturday",
                            6: "sunday"}
            if verbose or missed_exec:
                callback(
                    f"Function {function_name} was last executed on the {int(last_execution[0])}. ({weekday_dict[int(last_execution[1])]}) at {last_execution[2]}h{last_execution[3]}min.")

        else:
            missed_exec = True
            if verbose:
                callback(f"No last execution was logged for {function_name}.")

        check_statement = "This is within the schedule." if not missed_exec else f"*Hence, at least one scheduled execution was missed.*"
        if verbose or missed_exec:
            callback(check_statement)

        temp_dict[function] = missed_exec

    return temp_dict


def verify_schedule(function_schedule: dict[callable, list[int]]) -> None:
    """
    Validate function schedules to ensure no consecutive minutes are assigned.

    This function checks the provided schedule mapping of functions to their execution times.
    Consecutive minute values are not allowed for a single function, since a minute is the smallest
    unit of scheduling considered. If any function’s schedule includes consecutive minutes,
    a ValueError is raised.

    Parameters
    ----------
    function_schedule : dict of callable to list of int
        A mapping where keys are functions and values are lists describing their schedules.
        The fourth element of each schedule is expected to be either:
        - a single integer minute, or
        - a list of integers representing scheduled minutes.

    Raises
    ------
    ValueError
        If any function in the schedule has consecutive minutes defined.
    """
    for func, schedule in function_schedule.items():
        _, _ , _, minute = schedule
        if isinstance(minute, list):
            for entry in minute:
                if entry + 1 in minute:
                    raise ValueError(f"Consecutive minutes are not allowed! Please amend the schedule of {func.__name__}.")


def check_request_mapping(request_map: dict[str, callable], input_str: str, last_chatbot_input_str: str) -> (str, callable, callable, str):
    """
    Map a user request string to corresponding functions or responses.

    This function determines the appropriate action or response for a given user input,
    based on the provided request map. It distinguishes between executive requests
    (prefixed with "do"), descriptive requests, repeated queries, and invalid inputs.

    Parameters
    ----------
    request_map : dict of str to callable
        A mapping from input strings to functions that describe or execute actions.
        Descriptive functions (whose output to send) start with "Describe".
        Executive functions (who are to be executed) start with "Do".
    input_str : str
        The current input string provided by the user.
    last_chatbot_input_str : str
        The previous input string handled by the chatbot, used to check for duplicates.

    Returns
    -------
    tuple of (str, callable or None, callable or None, str or None)
        A tuple containing:
        - input_str : str
            The original input string.
        - executive_function : callable or None
            The function to execute if the input maps to an executive request, otherwise None.
        - descriptive_function : callable or None
            The function to describe the request if applicable, otherwise None.
        - output_str : str or None
            The response string to send to the user, or None if none is needed.
    """
    descriptive_function = executive_function = output_str = None  # to be over-written

    # commands:
    if input_str == last_chatbot_input_str:
        output_str = "You wrote the same query as last time. Please write something different first. This helps to prevent redundant executions."
    elif input_str.lower()[:2] == "do" and input_str.lower() in request_map:
        executive_function = request_map[input_str.lower()]
        output_str = "Done!"

    # descriptions:
    elif input_str.lower() in request_map:
        descriptive_function = request_map[input_str.lower()]
    elif "describe " + input_str.lower().strip() in request_map:
        descriptive_function = request_map["describe " + input_str.lower().strip()]
    elif input_str == "":
        output_str = ""  # empty input -> empty response
    else:
        output_str = "*Possible inputs are:*\n\n" + "\n".join(request_map.keys())

    # return all:
    return input_str, executive_function, descriptive_function, output_str

def missing_predictor_presets(pred_manager, presets, architecture: str = "LSTM") -> list:
    """
    Presets in `presets` for which `pred_manager` holds no `architecture` predictor.

    The live env indexes ``get_predictors_by_type_sorted(...)[0]`` per preset, which raised IndexError at
    import whenever the 30-day checkpoint-age filter left a preset empty. On a launchd KeepAlive agent that
    is a silent crash loop (2026-11-22: newest checkpoints 2026-10-11, so any restart after 11-10 loaded 0).
    """
    return [p for p in presets
            if not pred_manager.get_predictors_by_type_sorted(architecture=architecture, preset_type=p,
                                                               return_instances=False)]


def hold_until_predictors_available(missing: list, recheck, alert, sleep=None,
                                    recheck_seconds: float = 3600, realert_hours: float = 24,
                                    max_cycles: int = None) -> int:
    """
    Block (instead of crashing) while predictor presets are missing; resume once `recheck()` returns [].

    Sends one alert immediately, re-alerts every `realert_hours`, and re-runs `recheck()` (which should
    rebuild the PredictorManager and return the still-missing presets) every `recheck_seconds`. Staying
    alive keeps launchd's KeepAlive from restarting the process in a loop. Recovery: fine-tune (e.g.
    `fine_tune_predictors()` from a notebook/shell), after which the next recheck proceeds by itself.

    Returns
    -------
    int
        Number of wait cycles spent (0 if nothing was missing).
    """
    import time as _time
    sleep = sleep or _time.sleep
    if not missing:
        return 0
    cycles, waited_since_alert = 0, 0.0
    alert(missing)
    while missing:
        if max_cycles is not None and cycles >= max_cycles:
            break
        sleep(recheck_seconds)
        cycles += 1
        waited_since_alert += recheck_seconds
        missing = recheck()
        if missing and waited_since_alert >= realert_hours * 3600:
            alert(missing)
            waited_since_alert = 0.0
    return cycles


# --------------------------------------------------------------------------- checkpoint staleness
def checkpoint_date(path) -> datetime:
    """ Date encoded in the first 10 characters of a checkpoint file name (the same rule PredictorManager uses). """
    return datetime.strptime(Path(path).name[:10], "%Y-%m-%d")


def select_live_checkpoints(models_dir, max_age_days: int, now: datetime = None, window_days: int = 3) -> list:
    """
    Checkpoint files to load for live inference: per (architecture, preset), every checkpoint that is at most
    `max_age_days` old, PLUS - if the group has none that young - its newest generation (checkpoints within
    `window_days` of the group's newest). So the stale fallback applies PER PRESET (reviewer R2b, 2026-11-22):
    after a partial fine-tune (c1/c2 new, d* only from the previous generation) every preset still loads and
    nothing holds, while an old checkpoint with a better hit rate can never outrank the newest generation.

    The preset/architecture of a file is inferred from its name by `PredictorManager.add_predictor` on a fresh
    single-file manager, so two files can never overwrite each other (`PredictorManager.predictors` is keyed by
    name, which is only the preset plus the hit rate rounded to 4 decimals). No model is loaded.
    """
    from src.pipeline.predictors import PredictorManager   # local: keeps this module importable without torch
    now = now or datetime.now()
    groups = {}
    for f in Path(models_dir).glob("**/*.pt"):
        try:
            date = checkpoint_date(f)
            probe = PredictorManager(data_manager=None)
            probe.add_predictor(file_path=str(f))
        except (ValueError, OSError):
            continue
        for info in probe.predictors.values():
            groups.setdefault((info["architecture"], info["preset_type"]), []).append((date, f))
    selected = []
    for files in groups.values():
        newest = max(d for d, _ in files)
        young = [f for d, f in files if (now - d).days <= max_age_days]
        selected += young if young else [f for d, f in files if d > newest - timedelta(days=window_days)]
    return sorted(selected)


def load_live_predictor_manager(data_manager, models_dir, max_age_days: int, now: datetime = None):
    """ `PredictorManager` holding exactly `select_live_checkpoints(...)`. """
    from src.pipeline.predictors import PredictorManager
    pm = PredictorManager(data_manager=data_manager)
    for f in select_live_checkpoints(models_dir, max_age_days, now=now):
        pm.add_predictor(file_path=str(f))
    return pm


def preset_checkpoint_ages(pred_manager, presets, now: datetime = None, architecture: str = "LSTM") -> dict:
    """ {preset: age in days of the checkpoint the env would use (best val. HR), or None if there is none} """
    now = now or datetime.now()
    ages = {}
    for p in presets:
        best = pred_manager.get_predictors_by_type_sorted(architecture=architecture, preset_type=p,
                                                          return_instances=False, k_best=1)
        ages[p] = (now - checkpoint_date(best[0]["file_path"])).days if best else None
    return ages


def staleness_tag(ages: dict, max_age_days: int = 30) -> str:
    """ "" if every preset's checkpoint is within `max_age_days`; else "STALE MODELS (age Nd)" with N = the oldest. """
    known = [a for a in ages.values() if a is not None]
    oldest = max(known) if known else None
    return f"STALE MODELS (age {oldest}d)" if oldest is not None and oldest > max_age_days else ""


def pretrade_deadline(now: datetime = None, minutes: float = 35.0, hard_cap: tuple = (16, 50)) -> float:
    """
    Absolute wall-clock deadline (epoch seconds) for the pre-trade chain (ensure_leverage_coverage,
    update_portfolio): ``min(now + minutes, today at hard_cap)``. The hard cap keeps a late-starting step from
    running into predict_and_trade's 16:59 slot (reviewer R2, 2026-11-22). The cap only applies while `now` is
    before it: a manual run at 20:00 gets plain now + minutes, not an already-expired deadline.
    """
    now = now or datetime.now()
    deadline = now + timedelta(minutes=minutes)
    cap = now.replace(hour=hard_cap[0], minute=hard_cap[1], second=0, microsecond=0)
    if now < cap:
        deadline = min(deadline, cap)
    return deadline.timestamp()


def is_late_run(now: datetime, close: tuple = (17, 30)) -> bool:
    """ True at/after the XETRA close: a caught-up predict_and_trade from then on is tagged "LATE, after close". """
    return (now.hour, now.minute) >= close


def data_staleness_tag(last_bar, now: datetime = None, max_trading_days: int = 1) -> str:
    """
    "STALE DATA (last bar YYYY-MM-DD)" if the newest price bar is more than `max_trading_days` weekdays older than
    `now`, else "". At predict time (16:59) a healthy feed has today's bar (0 weekdays; Monday after a Friday bar is
    1). Exchange holidays are NOT modelled, so the first run after a holiday can show a false tag; that errs
    towards warning. Chief/reviewer R2c, 2026-11-22: predictions on a frozen feed (#62) must say so.
    """
    import numpy as np
    now = now or datetime.now()
    last = last_bar.date() if hasattr(last_bar, "date") else last_bar
    if int(np.busday_count(last, now.date())) > max_trading_days:
        return f"STALE DATA (last bar {last.isoformat()})"
    return ""
