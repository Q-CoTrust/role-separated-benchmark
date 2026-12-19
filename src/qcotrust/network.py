"""Minimal consumable entanglement substrate used only by infrastructure roles."""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import ExperimentConfig


@dataclass(frozen=True)
class PairQuote:
    available: bool
    visibility: float = 0.0


@dataclass
class PairStock:
    config: ExperimentConfig
    visibility_center: float
    stock: list[float] = field(default_factory=list)

    def advance(self, generation_uniform: float, visibility_uniform: float) -> None:
        self.stock = [
            visibility * self.config.pair_memory_decay
            for visibility in self.stock
            if visibility * self.config.pair_memory_decay
            >= self.config.minimum_usable_visibility
        ]
        if (
            generation_uniform < self.config.pair_generation_probability
            and len(self.stock) < self.config.maximum_pair_stock
        ):
            half = self.config.pair_visibility_half_width
            visibility = self.visibility_center + (2.0 * visibility_uniform - 1.0) * half
            self.stock.append(max(0.0, min(1.0, float(visibility))))

    def quote(self) -> PairQuote:
        if not self.stock:
            return PairQuote(False)
        return PairQuote(True, max(self.stock))

    def consume(self, quote: PairQuote) -> None:
        if not quote.available:
            raise ValueError("cannot consume an unavailable pair")
        index = max(range(len(self.stock)), key=self.stock.__getitem__)
        self.stock.pop(index)

    @property
    def size(self) -> int:
        return len(self.stock)
