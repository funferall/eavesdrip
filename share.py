"""Ordered parallel map whose jobs any worker of one run may execute.

build.py run gives every worker a shared job queue and a result queue of its
own. While a worker waits for its results, it runs queued jobs, its own or
another window's. A worker with no window left serves the queue until the run
ends. One heavy window therefore spreads over workers that would otherwise sit
idle. Jobs depend only on their arguments, and results come back in submission
order, so outputs do not depend on which process ran a job.

Without setup, imap is the built-in map, with the same interleaving as a loop."""

import collections, itertools, pickle, queue, traceback

_jobs = None  # shared queue of pickled (owner, ticket, function, argument)
_results = None  # per-worker queues of (ticket, pickled outcome)
_finished = None  # set by the parent once every window is complete
_me = None
_ahead = 1
_ready = {}  # ticket -> (ok, value) received by this worker
_tickets = itertools.count()


def setup(jobs, results, ids, finished):
    """Pool initializer part. ids hands each worker a distinct result queue."""
    global _jobs, _results, _finished, _me, _ahead
    _jobs, _results, _finished = jobs, results, finished
    _me = ids.get()
    # Enough queued work for every worker without holding much input in memory.
    _ahead = 4 * len(results)


def _run(data):
    owner, ticket, fn, arg = pickle.loads(data)
    try:
        outcome = (True, fn(arg))
    except Exception as e:
        outcome = (False, e)
    if owner == _me:
        _ready[ticket] = outcome
        return
    if not outcome[0]:
        # The traceback does not cross processes. Keep its text for the owner.
        outcome[1].add_note("".join(traceback.format_exception(outcome[1])))
    try:
        packed = pickle.dumps(outcome)
    except Exception:
        packed = pickle.dumps((False, RuntimeError(traceback.format_exc())))
    _results[owner].put((ticket, packed))


def _step(timeout):
    """Collect results that arrived, else run one queued job. True if either."""
    got = False
    while True:
        try:
            ticket, packed = _results[_me].get_nowait()
        except queue.Empty:
            break
        _ready[ticket] = pickle.loads(packed)
        got = True
    if got:
        return True
    try:
        data = _jobs.get(timeout=timeout)
    except queue.Empty:
        return False
    _run(data)
    return True


def imap(fn, items):
    """Yield fn(item) for each item in order. fn must be a module-level function."""
    if _jobs is None:
        yield from map(fn, items)
        return
    pending = collections.deque()
    items = iter(items)
    more = True

    def top_up():
        # Limit unfinished jobs, not the window from the oldest one: a slow job
        # at the head no longer stops new work from reaching idle workers.
        # Finished results wait here in order; the second cap bounds them.
        nonlocal more
        while more and len(pending) < 2 * _ahead:
            if sum(t not in _ready for t in pending) >= _ahead:
                return
            try:
                item = next(items)
            except StopIteration:
                more = False
                return
            ticket = next(_tickets)
            # Pickle here, so a bad argument fails in the caller.
            _jobs.put(pickle.dumps((_me, ticket, fn, item)))
            pending.append(ticket)

    while True:
        top_up()
        if not pending:
            return
        while pending[0] not in _ready:
            _step(0.005)
            top_up()
        ok, value = _ready.pop(pending.popleft())
        if not ok:
            raise value
        yield value


def serve():
    """Run other workers' jobs until the parent marks the run finished."""
    while not _finished.is_set():
        _step(0.05)
