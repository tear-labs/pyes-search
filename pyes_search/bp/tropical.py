"""Min-plus low-rank pair factors with optional sparse negative residuals."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TropicalPairFactor:
    """Implicit ``min_z left[a,z] + right[b,z]`` pair potential.

    Residual entries are non-positive corrections to exceptional pairs.  That
    restriction lets both hard min-sum and finite-temperature sum-product
    messages incorporate ``s`` exceptions in ``O(kr+s)`` without materializing
    the dense pair table.
    """

    target: int
    scope: tuple[int, int]
    left: tuple[tuple[float, ...], ...]
    right: tuple[tuple[float, ...], ...]
    residual: tuple[tuple[int, int, float], ...] = ()

    def __post_init__(self):
        if len(self.scope) != 2 or self.scope[0] != self.target:
            raise ValueError("tropical pair scope must contain target then neighbour")
        if self.scope[0] == self.scope[1] or not self.left or not self.right:
            raise ValueError("tropical pair variables and domains must be non-empty")
        rank = len(self.left[0])
        if rank < 1 or any(len(row) != rank for row in (*self.left, *self.right)):
            raise ValueError("tropical factor rows must share a positive rank")
        if any(
            not math.isfinite(value)
            for row in (*self.left, *self.right)
            for value in row
        ):
            raise ValueError("tropical factor values must be finite")
        seen = set()
        for a, b, delta in self.residual:
            if (
                (a, b) in seen
                or not 0 <= a < len(self.left)
                or not 0 <= b < len(self.right)
                or not math.isfinite(delta)
                or delta > 1e-12
            ):
                raise ValueError("invalid tropical sparse residual")
            seen.add((a, b))

    @property
    def rank(self) -> int:
        return len(self.left[0])

    def base_energy(self, a: int, b: int) -> float:
        return min(
            left + right
            for left, right in zip(self.left[a], self.right[b], strict=True)
        )

    def energy(self, a: int, b: int) -> float:
        value = self.base_energy(a, b)
        for row, column, delta in self.residual:
            if row == a and column == b:
                return value + delta
        return value


@dataclass(frozen=True)
class TropicalFit:
    factor: TropicalPairFactor
    dense_values: tuple[tuple[float, ...], ...]
    max_overestimate: float
    mean_overestimate: float
    exact_entries: int
    entries: int
    parameters: int


@dataclass(frozen=True)
class SampledTropicalFit:
    factor: TropicalPairFactor
    sampled_entries: int
    dense_entries: int
    base_max_overestimate: float
    base_mean_overestimate: float
    exact_sampled_entries: int
    parameters: int


def _validate_matrix(matrix) -> tuple[tuple[float, ...], ...]:
    matrix = tuple(tuple(float(value) for value in row) for row in matrix)
    if (
        not matrix
        or not matrix[0]
        or any(len(row) != len(matrix[0]) for row in matrix)
        or any(not math.isfinite(value) for row in matrix for value in row)
    ):
        raise ValueError("tropical fitting needs a finite rectangular matrix")
    return matrix


def fit_tropical_pair(
    matrix,
    *,
    rank: int,
    residuals_per_row: int = 0,
    target: int = 0,
    neighbour: int = 1,
) -> TropicalFit:
    """Fit a deterministic min-plus upper envelope by greedy column modes.

    A selected pivot column is represented exactly.  Residuation constructs
    every other column above the dense table, so sparse residual corrections
    are always non-positive and retain the fast message update.
    """

    matrix = _validate_matrix(matrix)
    rows, columns = len(matrix), len(matrix[0])
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError("tropical rank must be positive")
    if (
        isinstance(residuals_per_row, bool)
        or not isinstance(residuals_per_row, int)
        or residuals_per_row < 0
    ):
        raise ValueError("residuals-per-row must be non-negative")
    rank = min(rank, columns)
    pivots = []
    components = []
    approximation = [[math.inf] * columns for _ in range(rows)]
    for _ in range(rank):
        if not pivots:
            pivot = max(
                range(columns),
                key=lambda column: (
                    max(matrix[row][column] for row in range(rows))
                    - min(matrix[row][column] for row in range(rows)),
                    -column,
                ),
            )
        else:
            pivot = max(
                (column for column in range(columns) if column not in pivots),
                key=lambda column: (
                    max(
                        approximation[row][column] - matrix[row][column]
                        for row in range(rows)
                    ),
                    sum(
                        approximation[row][column] - matrix[row][column]
                        for row in range(rows)
                    ),
                    -column,
                ),
            )
        pivots.append(pivot)
        left = tuple(matrix[row][pivot] for row in range(rows))
        right = tuple(
            max(matrix[row][column] - left[row] for row in range(rows))
            for column in range(columns)
        )
        components.append((left, right))
        for row in range(rows):
            for column in range(columns):
                approximation[row][column] = min(
                    approximation[row][column], left[row] + right[column]
                )

    residual = []
    if residuals_per_row:
        for row in range(rows):
            errors = sorted(
                (
                    (matrix[row][column] - approximation[row][column], column)
                    for column in range(columns)
                    if matrix[row][column] < approximation[row][column] - 1e-12
                ),
                key=lambda item: (item[0], item[1]),
            )
            residual.extend(
                (row, column, delta)
                for delta, column in errors[:residuals_per_row]
            )

    left_rows = tuple(
        tuple(component[0][row] for component in components) for row in range(rows)
    )
    right_rows = tuple(
        tuple(component[1][column] for component in components)
        for column in range(columns)
    )
    factor = TropicalPairFactor(
        target,
        (target, neighbour),
        left_rows,
        right_rows,
        tuple(residual),
    )
    dense = tuple(
        tuple(factor.energy(row, column) for column in range(columns))
        for row in range(rows)
    )
    errors = [
        dense[row][column] - matrix[row][column]
        for row in range(rows)
        for column in range(columns)
    ]
    if min(errors) < -1e-9:
        raise RuntimeError("tropical upper-envelope fit fell below its dense table")
    return TropicalFit(
        factor=factor,
        dense_values=dense,
        max_overestimate=max(errors),
        mean_overestimate=sum(errors) / len(errors),
        exact_entries=sum(error <= 1e-9 for error in errors),
        entries=len(errors),
        parameters=(rows + columns) * rank + 3 * len(residual),
    )


def fit_sampled_tropical_cross(
    rows: int,
    columns: int,
    samples,
    pivots,
    *,
    target: int = 0,
    neighbour: int = 1,
) -> SampledTropicalFit:
    """Build an implicit factor from only pivot rows and columns.

    Each rank component uses one sampled row/column cross.  A component-wide
    shift makes it an upper bound on every observed entry; sparse non-positive
    residuals then interpolate all observations exactly.  Both observations
    and stored parameters are ``O((rows + columns) * rank)``.
    """

    if (
        isinstance(rows, bool)
        or not isinstance(rows, int)
        or rows < 1
        or isinstance(columns, bool)
        or not isinstance(columns, int)
        or columns < 1
    ):
        raise ValueError("sampled tropical dimensions must be positive integers")
    samples = {
        (int(row), int(column)): float(value)
        for (row, column), value in dict(samples).items()
    }
    if not samples or any(
        not 0 <= row < rows
        or not 0 <= column < columns
        or not math.isfinite(value)
        for (row, column), value in samples.items()
    ):
        raise ValueError("sampled tropical observations are invalid")
    pivots = tuple(dict.fromkeys((int(row), int(column)) for row, column in pivots))
    if not pivots or any(
        not 0 <= row < rows or not 0 <= column < columns for row, column in pivots
    ):
        raise ValueError("sampled tropical pivots are invalid")

    components = []
    for pivot_row, pivot_column in pivots:
        required = {
            *((row, pivot_column) for row in range(rows)),
            *((pivot_row, column) for column in range(columns)),
        }
        missing = required - samples.keys()
        if missing:
            raise ValueError(f"sampled tropical cross is missing entry {min(missing)}")
        center = samples[(pivot_row, pivot_column)]
        left = tuple(samples[(row, pivot_column)] for row in range(rows))
        right = tuple(
            samples[(pivot_row, column)] - center for column in range(columns)
        )
        shift = max(
            value - left[row] - right[column]
            for (row, column), value in samples.items()
        )
        components.append((left, tuple(value + shift for value in right)))

    left_rows = tuple(
        tuple(component[0][row] for component in components) for row in range(rows)
    )
    right_rows = tuple(
        tuple(component[1][column] for component in components)
        for column in range(columns)
    )

    def base(row, column):
        return min(
            left_rows[row][mode] + right_rows[column][mode]
            for mode in range(len(components))
        )

    errors = {
        pair: base(*pair) - value for pair, value in samples.items()
    }
    if min(errors.values()) < -1e-9:
        raise RuntimeError("sampled tropical envelope fell below an observed entry")
    residual = tuple(
        (row, column, -error)
        for (row, column), error in sorted(errors.items())
        if error > 1e-12
    )
    factor = TropicalPairFactor(
        target,
        (target, neighbour),
        left_rows,
        right_rows,
        residual,
    )
    if any(abs(factor.energy(*pair) - value) > 1e-9 for pair, value in samples.items()):
        raise RuntimeError("sampled tropical residuals failed to interpolate observations")
    return SampledTropicalFit(
        factor=factor,
        sampled_entries=len(samples),
        dense_entries=rows * columns,
        base_max_overestimate=max(errors.values()),
        base_mean_overestimate=sum(errors.values()) / len(errors),
        exact_sampled_entries=len(samples),
        parameters=(rows + columns) * len(components) + 3 * len(residual),
    )
