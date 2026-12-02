"""Resolve TCP endpoints at enrollment and reconnect without name lookup."""

import asyncio
import socket


def resolve_tcp(host, port):
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = tuple(dict.fromkeys(addresses))
    if not addresses:
        raise OSError(f"no TCP address for {host}:{port}")
    return addresses


async def connect_tcp(addresses, **kwargs):
    loop = asyncio.get_running_loop()
    for index, (family, kind, protocol, _, address) in enumerate(addresses):
        stream = socket.socket(family, kind, protocol)
        try:
            stream.setblocking(False)
            await loop.sock_connect(stream, address)
            return await asyncio.open_connection(sock=stream, **kwargs)
        except OSError:
            stream.close()
            if index + 1 == len(addresses):
                raise
        except BaseException:
            stream.close()
            raise
    raise ValueError("missing resolved TCP address")


async def close_tcp(writer):
    writer.close()
    try:
        await asyncio.wait_for(writer.wait_closed(), .2)
    except (OSError, asyncio.TimeoutError):
        writer.transport.abort()
    except asyncio.CancelledError:
        writer.transport.abort()
        raise
