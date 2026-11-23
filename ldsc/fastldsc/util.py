import numpy as np


def remove_brackets(x):
    return x.replace('[', '').replace(']', '').strip()


def s_fmt(x):
    '''LDSC's `s`: str(np.matrix(x)) without brackets (uses the global print options).'''
    return remove_brackets(str(np.atleast_2d(np.asarray(x))))


def remove_dtype(x):
    x = str(x)
    for t in ('int64', 'float64', 'object', 'int32'):
        x = x.replace('\ndtype: ' + t, '')
    return x


def sec_to_str(t):
    m, s = divmod(t, 60)
    h, m = divmod(m, 60)
    d, h = divmod(h, 24)
    f = ''
    if d > 0:
        f += '{D}d:'.format(D=d)
    if h > 0:
        f += '{H}h:'.format(H=h)
    if m > 0:
        f += '{M}m:'.format(M=m)
    f += '{S}s'.format(S=s)
    return f


class Logger(object):
    '''Log to stdout and to one .log file per output prefix.'''

    def __init__(self, prefixes, quiet=False):
        if isinstance(prefixes, str):
            prefixes = [prefixes]
        self.fhs = {p: open(p + '.log', 'w') for p in prefixes}
        self.quiet = quiet

    def log(self, msg, out=None, stdout_only=False):
        msg = str(msg)
        if not stdout_only:
            for p, fh in self.fhs.items():
                if out is None or out == p:
                    fh.write(msg + '\n')
                    fh.flush()
        if not self.quiet:
            print(msg, flush=True)

    def close(self):
        for fh in self.fhs.values():
            fh.close()


def set_print_options():
    import pandas as pd
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 500)
    pd.set_option('display.width', 1000)
    pd.set_option('display.float_format', '{:.4f}'.format)  # as LDSC 3.x (CBIIT)
    pd.set_option('display.max_colwidth', 1000)
    np.set_printoptions(linewidth=1000)
    np.set_printoptions(precision=4)


class Timer(object):
    '''Accumulates wall time per named stage (thread-safe enough for reporting).'''

    def __init__(self):
        import threading
        self.t = {}
        self.lock = threading.Lock()

    def add(self, name, dt):
        with self.lock:
            self.t[name] = self.t.get(name, 0.0) + dt

    class _Ctx(object):
        def __init__(self, timer, name):
            self.timer, self.name = timer, name

        def __enter__(self):
            import time
            self.t0 = time.time()

        def __exit__(self, *a):
            import time
            self.timer.add(self.name, time.time() - self.t0)

    def __call__(self, name):
        return Timer._Ctx(self, name)

    def report(self):
        return ', '.join('{}={:.2f}'.format(k, v) for k, v in self.t.items())


TIMER = Timer()
