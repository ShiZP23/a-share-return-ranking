"""Shared deduplication after 15:00 alignment, before any feature aggregation."""
import pandas as pd

def _clean_text_series(s: pd.Series) -> pd.Series:
    """Fast cleanup of punctuation/digits noise while keeping Chinese financial semantics."""
    return (
        s.fillna("")
        .astype(str)
        .str.replace(r"https?://\S+", " ", regex=True)
        .str.replace(r"[【】\[\]（）()《》“”\"'：:，,。\.！!？?；;、\-—/|]+", " ", regex=True)
        .str.replace(r"\d{4}年\d{1,2}月\d{1,2}日|\d{1,2}月\d{1,2}日", " ", regex=True)
        .str.strip()
    )



def deduplicate_news(aligned: pd.DataFrame) -> pd.DataFrame:
    frame = aligned.copy()
    frame["title_clean"] = _clean_text_series(frame["newstitle"])
    key = frame["title_clean"].str.replace(" ", "", regex=False).str.slice(0, 18)
    # A missing headline alone is not evidence of a duplicate.
    ids = frame["newsid"].astype("string").fillna(pd.Series(frame.index.astype(str),index=frame.index))
    frame["title_key"] = key.where(key.ne(""), "__id__" + ids)
    by = ["clean_ticker", "aligned_date"]
    frame = frame.sort_values(by + ["relevance", "newsts"], ascending=[True,True,False,True])
    return frame.drop_duplicates(by + ["title_key"],keep="first").copy()
