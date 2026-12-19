from typing import Optional

import pandas as pd


def ensure_range(
    frame: pd.DataFrame,
    column: str,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> None:
    if minimum is None and maximum is None:
        raise ValueError("At least one bound is required for range validation.")

    values = pd.to_numeric(frame[column], errors="coerce")
    invalid = values.isna()
    if minimum is not None:
        invalid |= values < minimum
    if maximum is not None:
        invalid |= values > maximum
    if invalid.any():
        examples = values.loc[invalid].head(5).tolist()
        raise ValueError(
            "{} contains values outside [{}, {}]: {}".format(
                column,
                minimum if minimum is not None else "-inf",
                maximum if maximum is not None else "inf",
                examples,
            )
        )
