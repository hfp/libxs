"""
LIBXS PREDICT from Python (ctypes): a thin Model over the C API,
Regressor/Classifier with fit/predict/predict_proba in the style of
scikit-learn, and a Forecaster of series. Requires numpy.

The shared library is LIBXS_LIB (a file, or a directory holding libxs.so) if
set. Otherwise the library sources of this checkout are compiled once with
-march=native into a cache (LIBXS_CACHE, default ~/.cache/libxs), keyed by the
sources and flags, so an edited source rebuilds and nothing is written into
the source tree. CC and CFLAGS override the compiler and its flags.
"""

import ctypes
import fcntl
import glob
import hashlib
import os
import subprocess
import sys
import tempfile
import numpy as np

AUTO_DECOMPOSE, RAW, SPREAD, PCA, SETDIFF, FISHER, RF, HKNN = (
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
)

AUTO, INTERPOLATE, CLASSIFY, TEMPORAL = 0, 1, 2, 4

_HERE = os.path.dirname(os.path.realpath(__file__))
_ROOT = os.path.dirname(_HERE)
_lib = None


def _build():
    """Path of a shared library compiled from this checkout's sources."""
    cc = os.environ.get("CC", "cc")
    flags = os.environ.get("CFLAGS", "-O2 -march=native").split()
    flags += ["-fPIC", "-shared", "-fopenmp", "-DLIBXS_BUILD"]
    srcs = sorted(glob.glob(os.path.join(_ROOT, "src", "*.c")))
    hdrs = sorted(
        glob.glob(os.path.join(_ROOT, "src", "*.h"))
        + glob.glob(os.path.join(_ROOT, "libxs", "*.h"))
    )
    if not srcs:
        raise OSError("no LIBXS sources under " + _ROOT)
    key = hashlib.sha1(" ".join([cc] + flags).encode())
    for name in srcs + hdrs + [os.path.join(_ROOT, "version.txt")]:
        with open(name, "rb") as f:
            key.update(f.read())
    cache = os.environ.get("LIBXS_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "libxs"
    )
    outdir = os.path.join(cache, key.hexdigest()[:16])
    target = os.path.join(outdir, "libxs.so")
    if not os.path.isfile(target):
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, ".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # parallel workers build once
            if not os.path.isfile(target):
                version = subprocess.run(
                    [
                        os.path.join(_ROOT, "scripts", "tool_version.sh"),
                        "libxs",
                        "-1",
                    ],
                    cwd=_ROOT,
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                with open(os.path.join(outdir, "libxs_version.h"), "w") as f:
                    f.write(version)
                fd, tmp = tempfile.mkstemp(suffix=".so", dir=outdir)
                os.close(fd)
                incs = [
                    outdir,
                    _ROOT,
                    os.path.join(_ROOT, "libxs"),
                    os.path.join(_ROOT, "src"),
                ]
                cmd = [cc] + flags + ["-I" + i for i in incs]
                cmd += ["-o", tmp] + srcs + ["-lm", "-lpthread", "-ldl"]
                try:
                    subprocess.run(cmd, check=True, capture_output=True)
                except subprocess.CalledProcessError as error:
                    os.unlink(tmp)
                    sys.stderr.write(error.stderr.decode(errors="replace"))
                    raise
                os.replace(tmp, target)
    return target


def library():
    """The loaded shared library, bound on first use."""
    global _lib
    if _lib is None:
        path = os.environ.get("LIBXS_LIB")
        if path and os.path.isdir(path):
            path = os.path.join(path, "libxs.so")
        lib = ctypes.CDLL(path or _build(), mode=ctypes.RTLD_GLOBAL)
        vp, dp, ci = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
        sz = ctypes.POINTER(ctypes.c_size_t)
        pd = ctypes.POINTER(ctypes.c_double)
        sig = {
            "libxs_init": ([], None),
            "libxs_predict_create": ([ci, ci], vp),
            "libxs_predict_destroy": ([vp], None),
            "libxs_predict_push": ([vp, vp, dp, dp], ci),
            "libxs_predict_push_weighted": (
                [vp, vp, dp, dp, ctypes.c_double],
                ci,
            ),
            "libxs_predict_build": ([vp, ci, ci, ctypes.c_double], ci),
            "libxs_predict_build_task": (
                [vp, ci, ci, ctypes.c_double, ci, ci],
                ci,
            ),
            "libxs_predict_shape": (
                [vp, ctypes.POINTER(ci), ctypes.POINTER(ci)],
                ci,
            ),
            "libxs_predict_eval_batch_task": (
                [vp, dp, dp, ci, ci, ci, ci],
                None,
            ),
            "libxs_predict_eval_flat": ([vp, dp, dp, dp, dp, dp, dp], None),
            "libxs_predict_neighbors": ([vp, vp, dp, ci, vp, dp, ci], ci),
            "libxs_predict_recalibrate_interval": ([vp, dp, dp, ci], ci),
            "libxs_predict_interval": (
                [vp, ci, ctypes.c_double, ctypes.c_double, pd, pd],
                ci,
            ),
            "libxs_predict_probability": (
                [vp, ci, ctypes.c_double, ctypes.POINTER(ctypes.c_double)],
                ci,
            ),
            "libxs_predict_prob_observe": (
                [vp, vp, vp, dp, ci, dp, dp, dp, ci, dp, vp, ci, ci],
                ci,
            ),
            "libxs_predict_save": ([vp, vp, sz], ci),
            "libxs_predict_load": ([vp, ctypes.c_size_t], vp),
        }
        for name, (args, res) in sig.items():
            func = getattr(lib, name)
            func.argtypes, func.restype = args, res
        lib.libxs_init()
        _lib = lib
    return _lib


def _ptr(array, offset=0):
    return ctypes.c_void_p(array.ctypes.data + offset)


def _rows(x):
    return np.ascontiguousarray(np.atleast_2d(np.asarray(x, np.float64)))


class Model(object):
    """
    One libxs_predict_t. Options name setters without their prefix, e.g.
    Model(4, 1, decompose=RF, neighbors=-1) calls libxs_predict_set_decompose
    and libxs_predict_set_neighbors before anything is pushed; a tuple passes
    several arguments.
    """

    def __init__(self, ninputs, noutputs, handle=None, **options):
        lib = library()
        self.handle = handle or lib.libxs_predict_create(ninputs, noutputs)
        if not self.handle:
            raise MemoryError("libxs_predict_create failed")
        self.ninputs, self.noutputs = ninputs, noutputs
        for name, value in options.items():
            args = value if isinstance(value, tuple) else (value,)
            args = [
                (
                    ctypes.c_double(a)
                    if isinstance(a, float)
                    else ctypes.c_int(int(a))
                )
                for a in args
            ]
            getattr(lib, "libxs_predict_set_" + name)(
                ctypes.c_void_p(self.handle), *args
            )

    def __getstate__(self):
        """A pickle carries the built model as libxs_predict_save writes it."""
        return {
            "ninputs": self.ninputs,
            "noutputs": self.noutputs,
            "blob": self.save() if getattr(self, "built", False) else None,
        }

    def __setstate__(self, state):
        if state["blob"] is None:
            raise ValueError("only a built model can be restored")
        handle = library().libxs_predict_load(
            state["blob"], len(state["blob"])
        )
        if not handle:
            raise ValueError("libxs_predict_load rejected the data")
        self.handle, self.built = handle, True
        self.ninputs, self.noutputs = state["ninputs"], state["noutputs"]

    def __del__(self):
        if getattr(self, "handle", None) and _lib is not None:
            _lib.libxs_predict_destroy(self.handle)
            self.handle = None

    def push(self, inputs, outputs=None, weights=None):
        """
        Push rows of inputs and outputs; weights optional, one per row.
        Without outputs a row is one timestep of a series
        (libxs_predict_set_series), of which the build makes the windows.
        """
        lib, x = library(), _rows(inputs)
        y = None if outputs is None else _rows(outputs)
        if y is not None:
            if x.shape[1] != self.ninputs or y.shape[1] != self.noutputs:
                raise ValueError("shape does not match the model")
            if x.shape[0] != y.shape[0]:
                raise ValueError("as many outputs as inputs are needed")
        sx, sy = 8 * x.shape[1], 8 * self.noutputs
        for i in range(x.shape[0]):
            row = None if y is None else _ptr(y, i * sy)
            if weights is None:
                rc = lib.libxs_predict_push(
                    None, self.handle, _ptr(x, i * sx), row
                )
            else:
                rc = lib.libxs_predict_push_weighted(
                    None,
                    self.handle,
                    _ptr(x, i * sx),
                    row,
                    float(weights[i]),
                )
            if 0 != rc:
                raise ValueError("libxs_predict_push rejected row %i" % i)

    def build(self, nclusters=0, order=0, quality=0.0, nthreads=None):
        """
        Builds the pushed rows with nthreads threads entering the collective
        libxs_predict_build_task together (the library's serial build left all
        but one core idle: an APSFailure fold took more than half an hour).
        """
        lib = library()
        ntasks = max(1, nthreads or os.cpu_count() or 1)
        if 1 == ntasks:
            rc = [
                lib.libxs_predict_build(self.handle, nclusters, order, quality)
            ]
        else:  # every task must be inside the call at once: one thread each
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(ntasks) as pool:
                rc = list(
                    pool.map(
                        lambda t: lib.libxs_predict_build_task(
                            self.handle, nclusters, order, quality, t, ntasks
                        ),
                        range(ntasks),
                    )
                )
        if any(0 != r for r in rc):
            raise RuntimeError("libxs_predict_build failed")
        nin, nout = ctypes.c_int(), ctypes.c_int()
        library().libxs_predict_shape(
            self.handle, ctypes.byref(nin), ctypes.byref(nout)
        )
        self.ninputs, self.noutputs = nin.value, nout.value
        self.built = True

    def eval(self, inputs, nthreads=None):
        """Outputs for rows of inputs, evaluated by nthreads threads."""
        lib, x = library(), _rows(inputs)
        count = x.shape[0]
        y = np.empty((count, self.noutputs))
        ntasks = max(1, min(count, nthreads or os.cpu_count() or 1))
        if 1 == ntasks:
            lib.libxs_predict_eval_batch_task(
                self.handle, _ptr(x), _ptr(y), count, 0, 0, 1
            )
        else:  # ctypes releases the GIL for the duration of each call
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(ntasks) as pool:
                list(
                    pool.map(
                        lambda t: lib.libxs_predict_eval_batch_task(
                            self.handle, _ptr(x), _ptr(y), count, 0, t, ntasks
                        ),
                        range(ntasks),
                    )
                )
        return y

    def eval_flat(self, inputs, interval=False):
        """
        (outputs, confidence) for rows of inputs; with interval followed by
        variance, lower and upper, the bounds as the model reports them
        (libxs_predict_set_quantile).
        """
        lib, x = library(), _rows(inputs)
        y = np.empty((x.shape[0], self.noutputs))
        c = np.empty_like(y)
        more = [np.empty_like(y) for i in range(3 if interval else 0)]
        sx, sy = 8 * self.ninputs, 8 * self.noutputs
        for i in range(x.shape[0]):
            rest = [_ptr(a, i * sy) for a in more] or [None, None, None]
            lib.libxs_predict_eval_flat(
                self.handle,
                _ptr(x, i * sx),
                _ptr(y, i * sy),
                _ptr(c, i * sy),
                *rest,
            )
        return (y, c) + tuple(more)

    def recalibrate_interval(self, inputs, outputs):
        """
        Fits the correction of the intervals from rows the model was not built
        from (libxs_predict_recalibrate_interval). False if nothing was fitted.
        """
        x, y = _rows(inputs), _rows(outputs)
        if x.shape[1] != self.ninputs or y.shape[1] != self.noutputs:
            raise ValueError("shape does not match the model")
        if x.shape[0] != y.shape[0]:
            raise ValueError("as many outputs as inputs are needed")
        return 0 == library().libxs_predict_recalibrate_interval(
            self.handle, _ptr(x), _ptr(y), x.shape[0]
        )

    def interval(self, lower, upper):
        """
        (lower, upper) of eval_flat at the coverage that was asked for
        (libxs_predict_interval); unchanged where no correction was fitted.
        """
        lib = library()
        lo = np.array(_rows(lower), np.float64)
        hi = np.array(_rows(upper), np.float64)
        a, b = ctypes.c_double(), ctypes.c_double()
        for i in range(lo.shape[0]):
            for j in range(lo.shape[1]):
                lib.libxs_predict_interval(
                    self.handle,
                    j,
                    lo[i, j],
                    hi[i, j],
                    ctypes.byref(a),
                    ctypes.byref(b),
                )
                lo[i, j], hi[i, j] = a.value, b.value
        return lo, hi

    def neighbors(self, inputs, output=0, size=32):
        """
        (positions, weights) of the stored entries that one row of inputs is
        answered from for an output, heaviest first (libxs_predict_neighbors).
        A position counts pushed rows; of a series it is the timestep at which
        the entry's window begins. Empty where no neighbours answer.
        """
        x = _rows(inputs)
        if 1 != x.shape[0] or x.shape[1] != self.ninputs:
            raise ValueError("one row of the model's inputs is needed")
        positions = np.zeros(max(1, size), np.intc)
        weights = np.zeros(max(1, size))
        n = library().libxs_predict_neighbors(
            None,
            self.handle,
            _ptr(x),
            output,
            _ptr(positions),
            _ptr(weights),
            len(positions),
        )
        return positions[:n].astype(int), weights[:n]

    def save(self):
        """The built model as bytes (libxs_predict_save)."""
        lib, size = library(), ctypes.c_size_t(0)
        lib.libxs_predict_save(self.handle, None, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        if 0 != lib.libxs_predict_save(self.handle, buf, ctypes.byref(size)):
            raise RuntimeError("libxs_predict_save failed")
        return buf.raw[: size.value]

    @classmethod
    def load(cls, data):
        handle = library().libxs_predict_load(data, len(data))
        if not handle:
            raise ValueError("libxs_predict_load rejected the data")
        nin, nout = ctypes.c_int(), ctypes.c_int()
        library().libxs_predict_shape(
            handle, ctypes.byref(nin), ctypes.byref(nout)
        )
        model = cls(nin.value, nout.value, handle=handle)
        model.built = True
        return model


class _Estimator(object):
    """
    Shared by Regressor and Classifier. The decomposition and the neighbour
    count are chosen by trial at build, as the samples do; the library's own
    default is plain kNN at a derived count. Absent inputs stay absent (NaN):
    the library omits them from distances, and a forest learns their side.
    """

    defaults = {}

    def __init__(
        self, decompose=AUTO_DECOMPOSE, neighbors=-1, nthreads=None, **options
    ):
        self.decompose, self.neighbors = decompose, neighbors
        self.nthreads, self.options = nthreads, options

    def _inputs(self, x, fit=False):
        x = _rows(x).copy()
        # absent: the library decides where it goes
        x[~np.isfinite(x)] = np.nan
        return x

    def _fit(self, x, y, weights):
        x = self._inputs(x, fit=True)
        y = _rows(np.asarray(y, np.float64).reshape(len(x), -1))
        self.model_ = Model(
            x.shape[1],
            y.shape[1],
            decompose=self.decompose,
            neighbors=self.neighbors,
            **dict(self.defaults, **self.options),
        )
        self.model_.push(x, y, weights)
        self.model_.build(nthreads=self.nthreads)
        return self


class Regressor(_Estimator):
    """
    Every output is a quantity (libxs_predict_set_quantity), even one that
    holds few integers, and the build's trials decide by squared error
    (libxs_predict_set_loss), the error a regressor is usually judged by.
    Either can be passed as an option to say otherwise.
    """

    defaults = {"quantity": 1, "loss": 2}

    def fit(self, x, y, sample_weight=None):
        return self._fit(x, y, sample_weight)

    def predict(self, x):
        y = self.model_.eval(self._inputs(x), self.nthreads)
        return y[:, 0] if 1 == y.shape[1] else y


class Classifier(_Estimator):
    """
    One discrete output: classes are pushed as 0..K-1. predict_proba reports
    the model's distribution where it has one (neighbour modes); a forest
    reports the probability of its top class only, which is spread evenly over
    the others (proba_kind_ says which of the two a fitted model gives).
    """

    def fit(self, x, y, sample_weight=None):
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        self._fit(x, codes.astype(np.float64), sample_weight)
        self.proba_kind_ = None
        return self

    def predict(self, x):
        codes = self.model_.eval(self._inputs(x), self.nthreads)[:, 0]
        idx = np.clip(np.rint(codes), 0, len(self.classes_) - 1).astype(int)
        return self.classes_[idx]

    def predict_proba(self, x):
        lib, x = library(), self._inputs(x)
        k, n = len(self.classes_), x.shape[0]
        proba = np.zeros((n, k))
        sx = 8 * x.shape[1]

        values, probs = np.zeros((n, k)), np.zeros((n, k))
        sizes = np.zeros(n, dtype=int)

        def rows(lo, hi):
            """Distributions of rows lo..hi-1; False where a row has none."""
            novel = ctypes.c_double()
            for i in range(lo, hi):
                size = lib.libxs_predict_prob_observe(
                    None,
                    self.model_.handle,
                    None,
                    _ptr(x, i * sx),
                    0,
                    None,
                    _ptr(values, i * 8 * k),
                    _ptr(probs, i * 8 * k),
                    k,
                    ctypes.byref(novel),
                    None,
                    k,
                    0,
                )
                if size <= 0 or k < size:
                    return False
                sizes[i] = size
            return True

        # without a context the model is read-only, so rows are scored by
        # nthreads threads at once (ctypes releases the GIL during each call);
        # the threads only call, and the rows are assembled afterwards
        ntasks = max(1, min(n, self.nthreads or os.cpu_count() or 1))
        if 1 == ntasks:
            ok = rows(0, n)
        else:
            from concurrent.futures import ThreadPoolExecutor

            bounds = [n * t // ntasks for t in range(ntasks + 1)]
            with ThreadPoolExecutor(ntasks) as pool:
                ok = all(
                    pool.map(
                        lambda t: rows(bounds[t], bounds[t + 1]), range(ntasks)
                    )
                )
        if ok:
            held = np.arange(k)[None, :] < sizes[:, None]
            idx = np.clip(np.rint(values), 0, k - 1).astype(int)
            r = np.nonzero(held)[0]
            proba[r, idx[held]] = probs[held]
            total = proba.sum(axis=1, keepdims=True)
            np.divide(proba, total, out=proba, where=0 < total)
        kind = "distribution" if ok else "top-class"
        if "top-class" == kind:
            y, conf = self.model_.eval_flat(x)
            p = ctypes.c_double()
            for i in range(n):
                lib.libxs_predict_probability(
                    self.model_.handle, 0, float(conf[i, 0]), ctypes.byref(p)
                )
                top = int(np.clip(np.rint(y[i, 0]), 0, k - 1))
                q = min(max(p.value, 0.0), 1.0)
                proba[i, :] = (1.0 - q) / (k - 1) if 1 < k else 0.0
                proba[i, top] = q if 1 < k else 1.0
        self.proba_kind_ = kind
        return proba


class Forecaster(object):
    """
    Forecasts of a series from its own past. fit(values) takes timesteps in
    rows and series observed together in columns (or one series as a vector)
    and builds one model per series to forecast (targets, default all). Each
    reads the last window timesteps of all series and gives horizon steps.

    window > 0 fixes the window, 0 lets the build choose one of at most
    max_window timesteps, and a negative one chooses by trial
    (libxs_predict_set_series). quantile > 0 asks for intervals
    (libxs_predict_set_quantile), which calibrate() corrects. Options name
    setters as for Model, e.g. diff=0 or series_persist=0.
    """

    def __init__(
        self,
        horizon=1,
        window=0,
        max_window=64,
        targets=None,
        quantile=0.0,
        quality=0.0,
        nthreads=None,
        **options
    ):
        self.horizon, self.window, self.max_window = (
            horizon,
            window,
            max_window,
        )
        self.targets, self.quantile, self.quality = targets, quantile, quality
        self.nthreads, self.options = nthreads, options

    @staticmethod
    def _series(values):
        v = np.asarray(values, np.float64)
        return np.ascontiguousarray(v.reshape(len(v), -1))

    def fit(self, values):
        v = self._series(values)
        nseries = v.shape[1]
        lags = self.window if 0 < self.window else self.max_window
        self.targets_ = list(
            range(nseries) if self.targets is None else self.targets
        )
        self.models_ = []
        for target in self.targets_:
            options = {
                "mode": TEMPORAL,
                "series": (nseries, self.window),
                "target": target,
            }
            if 0 < self.quantile:
                options["quantile"] = float(self.quantile)
            options.update(self.options)
            model = Model(nseries * lags, self.horizon, **options)
            model.push(v)
            model.build(0, 2, self.quality, self.nthreads)
            self.models_.append(model)
        self.windows_ = [m.ninputs // nseries for m in self.models_]
        self.window_ = max(self.windows_)
        self.values_, self.vector_ = v, 1 == np.ndim(values)
        return self

    def _queries(self, history, origins):
        """The series to read, the origins in it, and whether one was asked."""
        v = self.values_ if history is None else self._series(history)
        if v.shape[1] != self.values_.shape[1]:
            raise ValueError("history does not hold the fitted series")
        one = origins is None
        at = np.atleast_1d(np.asarray(len(v) if one else origins, int))
        if 0 == len(at) or at.min() < self.window_ or len(v) < at.max():
            raise ValueError("an origin needs window_ timesteps before it")
        return v, at, one

    @staticmethod
    def _windows(v, at, window):
        """Rows as a model reads them: series after series, oldest first."""
        rows = np.empty((len(at), v.shape[1] * window))
        for i, t in enumerate(at):
            rows[i] = v[t - window : t].T.reshape(-1)
        return rows

    def _result(self, out, one):
        out = out[:, :, 0] if self.vector_ else out
        return out[0] if one else out

    def predict(self, history=None, origins=None):
        """
        The horizon values past the fitted series or past history, which is
        laid out as fit takes it; step after step in rows, a column per
        target unless a vector was fitted. With origins there is a forecast
        per origin t, read from history[t - window_:t], along a leading axis.
        Origins inside the fitted series are answered by models holding them.
        """
        v, at, one = self._queries(history, origins)
        out = np.empty((len(at), self.horizon, len(self.models_)))
        for k, (model, w) in enumerate(zip(self.models_, self.windows_)):
            out[:, :, k] = model.eval(self._windows(v, at, w), self.nthreads)
        return self._result(out, one)

    def interval(self, history=None, origins=None):
        """
        (lower, upper) of the forecasts predict gives for the same arguments,
        corrected where calibrate() was called. The bounds are of the model's
        own forecast: where the build draws forecasts toward the last value or
        lets lines share (libxs_predict_set_series), predict's value can lie
        outside of them.
        """
        if not 0 < self.quantile:
            raise ValueError("intervals need a quantile at construction")
        v, at, one = self._queries(history, origins)
        lower = np.empty((len(at), self.horizon, len(self.models_)))
        upper = np.empty_like(lower)
        for k, (model, w) in enumerate(zip(self.models_, self.windows_)):
            rows = self._windows(v, at, w)
            lo, hi = model.eval_flat(rows, interval=True)[3:]
            lower[:, :, k], upper[:, :, k] = model.interval(lo, hi)
        return self._result(lower, one), self._result(upper, one)

    def calibrate(self, values, start=None):
        """
        Fits the correction of the intervals from timesteps the models were
        not built from: values holds the fitted series and continues it, and
        every origin from start (default: the end of the fitted series) with
        its horizon inside values is used. False if a model fitted nothing.
        """
        v = self._series(values)
        first = len(self.values_) if start is None else start
        at = np.arange(max(first, self.window_), len(v) - self.horizon + 1)
        if 0 == len(at):
            raise ValueError("no origin with its horizon past start")
        steps = at[:, None] + np.arange(self.horizon)[None, :]
        done = True
        for model, w, target in zip(
            self.models_, self.windows_, self.targets_
        ):
            rows = self._windows(v, at, w)
            if not model.recalibrate_interval(rows, v[steps, target]):
                done = False
        return done

    def neighbors(
        self, history=None, origin=None, target=None, step=0, size=32
    ):
        """
        (origins, weights) of the past the forecast of a target at a step is
        read from, heaviest first: an origin t names values_[t - w:t] of the
        fitted series as the window resembling the query's, and values_[t:]
        as what followed it (w is the target's entry of windows_). Empty
        where no neighbours answer, as with a forest.
        """
        k = 0 if target is None else self.targets_.index(target)
        v, at, one = self._queries(history, origin)
        if 1 != len(at):
            raise ValueError("one origin is needed")
        rows = self._windows(v, at, self.windows_[k])
        positions, weights = self.models_[k].neighbors(rows, step, size)
        return positions + self.windows_[k], weights
