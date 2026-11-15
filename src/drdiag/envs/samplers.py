"""1-D training distributions for one hidden property (docs/03 §1).

The training range [low, high] has four regions:
  common  uniform density (the reference density, 1)
  rare    a band sampled at rho_rare x the common density
  hole    an interior band that is never sampled (values on both sides are)
  beyond  outside [low, high]; test only, never sampled

The distribution is piecewise uniform, so it is sampled exactly: pick a segment with probability
proportional to length x density, then a uniform point inside it.
"""

import dataclasses

import jax
import jax.numpy as jp
import numpy as np

REGIONS = ("common", "rare", "hole", "beyond")
COMMON, RARE, HOLE, BEYOND = range(len(REGIONS))


@dataclasses.dataclass(frozen=True)
class RegionSampler:
    low: float
    high: float
    hole: tuple[float, float] | None = None
    rare: tuple[float, float] | None = None
    rho_rare: float = 0.05

    def __post_init__(self):
        if not self.low < self.high:
            raise ValueError(f"need low < high, got [{self.low}, {self.high}]")
        if self.hole is not None:
            a, b = self.hole
            if not self.low < a < b < self.high:
                raise ValueError(f"hole {self.hole} must lie strictly inside ({self.low}, {self.high})")
        if self.rare is not None:
            a, b = self.rare
            if not self.low <= a < b <= self.high:
                raise ValueError(f"rare band {self.rare} must lie inside [{self.low}, {self.high}]")
            if not 0.0 < self.rho_rare <= 1.0:
                raise ValueError(f"rho_rare must be in (0, 1], got {self.rho_rare}")
        if self.hole is not None and self.rare is not None:
            if self.rare[0] < self.hole[1] and self.hole[0] < self.rare[1]:
                raise ValueError(f"rare band {self.rare} overlaps hole {self.hole}")

    @classmethod
    def from_config(cls, cfg: dict) -> "RegionSampler":
        return cls(
            low=cfg["train_range"][0],
            high=cfg["train_range"][1],
            hole=tuple(cfg["hole"]) if cfg.get("hole") else None,
            rare=tuple(cfg["rare_band"]) if cfg.get("rare_band") else None,
            rho_rare=cfg.get("rho_rare", 0.05),
        )

    def segments(self) -> list[tuple[float, float, int, float]]:
        """Sampled segments as (start, end, region, probability), in order, probabilities summing to 1."""
        cuts = {self.low, self.high}
        for band in (self.hole, self.rare):
            if band is not None:
                cuts.update(band)
        edges = sorted(cuts)
        segs = []
        for a, b in zip(edges[:-1], edges[1:]):
            region = self.region_of((a + b) / 2)
            if region == HOLE:
                continue
            segs.append((a, b, region, (b - a) * (self.rho_rare if region == RARE else 1.0)))
        total = sum(w for *_, w in segs)
        return [(a, b, r, w / total) for a, b, r, w in segs]

    def region_of(self, x: float) -> int:
        """Region code of a single value (python-side; for labels and evaluation grids)."""
        if not self.low <= x <= self.high:
            return BEYOND
        if self.hole is not None and self.hole[0] < x < self.hole[1]:
            return HOLE
        if self.rare is not None and self.rare[0] <= x <= self.rare[1]:
            return RARE
        return COMMON

    def region_probs(self) -> dict[str, float]:
        probs = {name: 0.0 for name in REGIONS}
        for *_, region, p in self.segments():
            probs[REGIONS[region]] += p
        return probs

    def sample(self, key: jax.Array) -> jax.Array:
        """One float32 sample; jit- and vmap-safe."""
        segs = self.segments()
        starts = jp.array([a for a, *_ in segs], dtype=jp.float32)
        ends = jp.array([b for _, b, *_ in segs], dtype=jp.float32)
        logp = jp.log(jp.array([p for *_, p in segs], dtype=jp.float32))
        k_seg, k_pos = jax.random.split(key)
        i = jax.random.categorical(k_seg, logp)
        u = jax.random.uniform(k_pos, dtype=jp.float32)
        return starts[i] + u * (ends[i] - starts[i])

    def density(self, x: np.ndarray) -> np.ndarray:
        """Probability density at x (numpy; for tests and plots)."""
        x = np.asarray(x, dtype=np.float64)
        out = np.zeros_like(x)
        for a, b, _, p in self.segments():
            out = np.where((x >= a) & (x < b), p / (b - a), out)
        return out
