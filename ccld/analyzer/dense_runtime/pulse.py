"""Optional local observer of a real outstanding PP device barrier."""
def start():
    import ctypes,os,time,threading,socket,atexit,struct
    read=ctypes.CDLL(None).ccldPassivePendingPp
    read.argtypes=[ctypes.POINTER(ctypes.c_uint64)]
    read.restype=ctypes.c_int
    stop=threading.Event()
    def watch():
        arr=(ctypes.c_uint64*4)()
        out=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        out.connect(os.environ["NCCL_CCLD_NODE_SOCKET"]+".pp")
        try:
            while not stop.wait(.025):
                if read(arr):
                    out.sendall(struct.pack('<5Q',*arr,time.monotonic_ns()))
        finally:out.close()
    thread=threading.Thread(target=watch,daemon=True)
    thread.start()
    def close():
        stop.set();thread.join(.2)
    atexit.register(close)
