"""
LIBXS PREDICT from Python (ctypes): a thin Model over the C API, and
Regressor/Classifier with fit/predict/predict_proba in the style of
scikit-learn. Requires numpy.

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

    def push(self, inputs, outputs, weights=None):
        """Push rows of inputs and outputs; weights optional, one per row."""
        lib, x, y = library(), _rows(inputs), _rows(outputs)
        if x.shape[1] != self.ninputs or y.shape[1] != self.noutputs:
            raise ValueError("shape does not match the model")
        if x.shape[0] != y.shape[0]:
            raise ValueError("as many outputs as inputs are needed")
        sx, sy = 8 * self.ninputs, 8 * self.noutputs
        for i in range(x.shape[0]):
            if weights is None:
                rc = lib.libxs_predict_push(
                    None, self.handle, _ptr(x, i * sx), _ptr(y, i * sy)
                )
            else:
                rc = lib.libxs_predict_push_weighted(
                    None,
                    self.handle,
                    _ptr(x, i * sx),
                    _ptr(y, i * sy),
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

    def eval_flat(self, inputs):
        """(outputs, confidence) for rows of inputs."""
        lib, x = library(), _rows(inputs)
        y = np.empty((x.shape[0], self.noutputs))
        c = np.empty_like(y)
        sx, sy = 8 * self.ninputs, 8 * self.noutputs
        for i in range(x.shape[0]):
            lib.libxs_predict_eval_flat(
                self.handle,
                _ptr(x, i * sx),
                _ptr(y, i * sy),
                _ptr(c, i * sy),
                None,
                None,
                None,
            )
        return y, c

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
    default is plain kNN at a derived count. Absent inputs take the median.
    """

    defaults = {}

    def __init__(
        self, decompose=AUTO_DECOMPOSE, neighbors=-1, nthreads=None, **options
    ):
        self.decompose, self.neighbors = decompose, neighbors
        self.nthreads, self.options = nthreads, options

    def _inputs(self, x, fit=False):
        x = _rows(x).copy()
        if fit:  # a tree decomposition refuses absent inputs at build
            med = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
            self.median_ = np.where(np.isfinite(med), med, 0.0)
        bad = ~np.isfinite(x)
        if bad.any():
            x[bad] = np.take(self.median_, np.nonzero(bad)[1])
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
