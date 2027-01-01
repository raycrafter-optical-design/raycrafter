"""The worker process of ``work_sharing``: ``python -m`` runs it.

It is sent a function with its context, and then items; it answers each item with the result of the
function, or with what it raised. It ends when its standard input does, in the middle of an item too.
"""

from __future__ import annotations

import gc
import os
import pickle
import queue
import sys
import threading
import time
from typing import Any, BinaryIO

from raycrafter.core.work_sharing import receive, send

COLLECT_EVERY_S = 2.0


def _listen(requests: BinaryIO, waiting: queue.SimpleQueue[bytes]) -> None:
    """Take in what is sent, and end the process at once when the other end has gone."""
    while (message := receive(requests)) is not None:
        waiting.put(message)
    os._exit(0)


def _answer(function: Any, context: Any, item: bytes) -> bytes:
    try:
        return pickle.dumps((True, function(context, pickle.loads(item))), pickle.HIGHEST_PROTOCOL)
    except Exception as error:  # raised again where the result is waited for
        try:
            reply = pickle.dumps((False, error), pickle.HIGHEST_PROTOCOL)
            pickle.loads(reply)  # some exceptions cannot be made again
        except Exception:
            reply = pickle.dumps((False, RuntimeError(f"{type(error).__name__}: {error}")))
        return reply


def main() -> None:
    """Answer until the input ends."""
    # The real standard output is for the replies; what a library prints goes to standard error
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    waiting: queue.SimpleQueue[bytes] = queue.SimpleQueue()
    threading.Thread(target=_listen, args=(sys.stdin.buffer, waiting), daemon=True).start()
    function, context = None, None
    collected = time.monotonic()
    gc.freeze()  # the modules: nothing of theirs is freed, and looking through them takes time
    while True:
        message = waiting.get()
        if message[:1] == b"c":
            function, context = pickle.loads(message[1:])
        else:
            send(replies, _answer(function, context, message[1:]))
            # An Optiland optic refers to itself, so Python frees it only when it happens to look: the
            # builds of a search came to 0.3 GB
            if time.monotonic() - collected > COLLECT_EVERY_S:
                gc.collect()
                collected = time.monotonic()


if __name__ == "__main__":
    main()
