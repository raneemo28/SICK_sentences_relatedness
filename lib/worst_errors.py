"""Inspect largest over- and under-predictions."""


def worst_errors(df_test, k=3):
    """Largest over- and under-predictions (predicted - gold)."""
    err = df_test.predicted - df_test.relatedness_score
    cols = ["sentence_A", "sentence_B", "relatedness_score", "predicted"]
    return df_test.loc[err.nlargest(k).index, cols], df_test.loc[err.nsmallest(k).index, cols]
