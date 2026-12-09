import pandas as pd


def is_text(s: pd.Series) -> bool:
    """True for object and pandas string dtypes (pandas 3 uses 'str' by default)."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
