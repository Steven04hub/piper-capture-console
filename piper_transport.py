"""Native Linux SocketCAN transport for PiPER."""
from piper_can_link import CHANNEL, control_fault, interface_problem

LINK_NAME = CHANNEL


def connection_options():
    problem = interface_problem()
    if problem:
        raise ConnectionError(problem)
    return {"interface": "socketcan", "channel": CHANNEL}
