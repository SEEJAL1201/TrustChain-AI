import copy
import numpy as np

from .config import LEAK_PRIOR, RULE_PRIORS, SOURCE_PRIORS


class BeliefState:
    def __init__(self, rules=None, sources=None, leak=None, version=0, n_outcomes=0):
        self.rules = rules or {k: list(v) for k, v in RULE_PRIORS.items()}
        self.sources = sources or {k: list(v) for k, v in SOURCE_PRIORS.items()}
        self.leak = leak or list(LEAK_PRIOR)
        self.version = version
        self.n_outcomes = n_outcomes

    @staticmethod
    def _mean(ab):
        return ab[0] / (ab[0] + ab[1])

    def rule_mean(self, name):
        return self._mean(self.rules[name])

    def source_mean(self, name):
        return self._mean(self.sources[name])

    def leak_mean(self):
        return self._mean(self.leak)

    def means(self):
        return {
            "rules": {k: self._mean(v) for k, v in self.rules.items()},
            "sources": {k: self._mean(v) for k, v in self.sources.items()},
            "leak": self.leak_mean(),
        }

    def sample(self, rng, n):
        return {
            "rules": {k: rng.beta(v[0], v[1], n) for k, v in self.rules.items()},
            "sources": {k: rng.beta(v[0], v[1], n) for k, v in self.sources.items()},
            "leak": rng.beta(self.leak[0], self.leak[1], n),
        }

    def to_dict(self):
        return {
            "rules": self.rules,
            "sources": self.sources,
            "leak": self.leak,
            "version": self.version,
            "n_outcomes": self.n_outcomes,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            {k: list(v) for k, v in d["rules"].items()},
            {k: list(v) for k, v in d["sources"].items()},
            list(d["leak"]),
            d.get("version", 0),
            d.get("n_outcomes", 0),
        )

    def copy(self):
        return copy.deepcopy(self)

    def component(self, kind, name):
        if kind == "leak":
            return self.leak
        return (self.rules if kind == "rule" else self.sources)[name]
