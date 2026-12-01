"""Readiness of a child process pipe on Linux (POSIX)."""
import select


def readable(stream, timeout):
    return bool(select.select([stream], [], [], timeout)[0])
