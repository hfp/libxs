"""
LIBXS PREDICT as a TabArena model (AutoGluon AbstractModel), at the library's
defaults: the decomposition and the neighbour count chosen by trial at build,
nothing searched. libxs_predict.py is taken from beside this file, or from
LIBXSROOT/python to measure another checkout. This file must stay importable
on its own: Ray workers unpickle the class from here.
"""

import os
import sys

import numpy as np
from autogluon.core.models import AbstractModel
from autogluon.features import LabelEncoderFeatureGenerator

_ROOT = os.environ.get("LIBXSROOT") or os.path.dirname(
    os.path.dirname(os.path.realpath(__file__))
)
sys.path.insert(0, os.path.join(_ROOT, "python"))
import libxs_predict  # noqa: E402


class LibxsModel(AbstractModel):
    ag_key = "LIBXS"
    ag_name = "LIBXS"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._feature_generator = None

    def _preprocess(self, X, is_train=False, **kwargs):
        """Categories become their codes; absent values stay NaN."""
        X = super()._preprocess(X, **kwargs)
        if is_train:
            self._feature_generator = LabelEncoderFeatureGenerator(verbosity=0)
            self._feature_generator.fit(X=X)
        if self._feature_generator.features_in:
            X = X.copy()
            X[self._feature_generator.features_in] = (
                self._feature_generator.transform(X=X)
            )
        return X.to_numpy(dtype=np.float64)

    def _fit(self, X, y, num_cpus=1, **kwargs):
        # the build's OpenMP threads, read when the library first loads
        os.environ.setdefault("OMP_NUM_THREADS", str(max(1, int(num_cpus))))
        X = self.preprocess(X, is_train=True)
        if "regression" == self.problem_type:
            self.model = libxs_predict.Regressor(nthreads=num_cpus)
        else:
            self.model = libxs_predict.Classifier(nthreads=num_cpus)
        self.model.fit(X, np.asarray(y))

    def _predict_proba(self, X, **kwargs):
        X = self.preprocess(X, **kwargs)
        if "regression" == self.problem_type:
            return self.model.predict(X)
        proba = self.model.predict_proba(X)
        # a class absent from this fold's training rows gets no column
        full = np.zeros((len(X), self.num_classes))
        full[:, self.model.classes_.astype(int)] = proba
        return self._convert_proba_to_unified_form(full)

    def _get_default_auxiliary_params(self):
        params = super()._get_default_auxiliary_params()
        params.update({"valid_raw_types": ["int", "float", "category"]})
        return params

    @classmethod
    def supported_problem_types(cls):
        return ["binary", "multiclass", "regression"]

    @classmethod
    def config_generator(cls):
        """The default configuration alone: there is nothing to search."""
        from tabarena.utils.config_utils import ConfigGenerator

        return ConfigGenerator(
            model_cls=cls, manual_configs=[{}], search_space={}
        )
