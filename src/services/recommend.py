# src/services/recommend.py (SIMPLIFIED VERSION)
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List

import pandas as pd
import numpy as np
from scipy.sparse import vstack
from sklearn.metrics.pairwise import cosine_similarity

from src.data_loader import load_ratings, load_links
from src.preprocessing import build_movie_features
from src.models.content_based import ContentBasedRecommender
from src.models.item_knn import ItemKNN
from src.services.user_profile import (
    build_user_seed_movies,
    explain_cbf_from_seeds,
)

# ========== SIMPLE THRESHOLD ==========
MIN_RATINGS_FOR_COLLAB = 10  # Duy nhất 1 threshold
MIN_RATINGS_FOR_CF = MIN_RATINGS_FOR_COLLAB  # Alias for backward compatibility

# ========== GLOBAL CACHE ==========
_MOVIES_DF: Optional[pd.DataFrame] = None
_LINKS_DF: Optional[pd.DataFrame] = None
_X = None
_CB: Optional[ContentBasedRecommender] = None
_KNN: Optional[ItemKNN] = None


@dataclass
class RecResult:
    mode: str
    explanation: str
    recs_df: pd.DataFrame


def init_system(use_enriched_movies: bool = False) -> None:
    """
    Initialize: Content-Based + ItemKNN only
    
    Strategy:
    - Load enriched data (for poster_path in UI)
    - But ONLY use genres/tags for TF-IDF features (high precision)
    """
    global _MOVIES_DF, _LINKS_DF, _X, _CB, _KNN

    print("="*60)
    print("INITIALIZING RECOMMENDATION SYSTEM")
    print("="*60)
    
    # Load enriched data FOR UI (has posters)
    # But DON'T use enriched fields for features
    _MOVIES_DF, _X, _, _ = build_movie_features(
        use_enriched_movies=True,   # ← Load enriched (has poster_path)
        use_enriched_features=False # ← Don't use overview/cast for TF-IDF
    )
    
    # DEBUG: Check what we loaded
    print(f"→ Loaded {len(_MOVIES_DF)} movies")
    print(f"→ Has poster_path? {'poster_path' in _MOVIES_DF.columns}")
    if 'poster_path' in _MOVIES_DF.columns:
        n_posters = _MOVIES_DF['poster_path'].notna().sum()
        print(f"→ Movies with posters: {n_posters}/{len(_MOVIES_DF)}")
    print(f"→ Using genres + tags for features (NOT overview/cast)")
    print("="*60)
    
    _LINKS_DF = load_links()
    _CB = ContentBasedRecommender(_MOVIES_DF, _X)
    
    print("  Training ItemKNN...")
    ratings = load_ratings()
    _KNN = ItemKNN(k_neighbors=100, min_support=2)
    _KNN.fit(ratings)
    
    print("✓ System ready!")
    print("="*60 + "\n")


def _ensure_init() -> None:
    if any(x is None for x in [_MOVIES_DF, _LINKS_DF, _CB, _KNN, _X]):
        raise RuntimeError("System chưa init. Gọi init_system() trước.")


def _merge_links(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return df
    return df.merge(_LINKS_DF, on="movieId", how="left")


def _user_rating_count(user_id: int) -> int:
    r = load_ratings()
    return int((r["userId"].astype(int) == int(user_id)).sum())


# ========== 2 FUNCTIONS - THAT'S IT! ==========

def recommend_by_seed(movie_id: int, top_k: int = 10) -> RecResult:
    """
    GUEST: Content-based item-to-item
    """
    _ensure_init()
    movie_id = int(movie_id)

    ids = _CB.recommend_similar(movie_id, top_k=top_k)
    if not ids:
        return RecResult(
            mode="content",
            explanation="Không tìm thấy phim tương tự.",
            recs_df=_MOVIES_DF.iloc[0:0],
        )

    recs_df = _MOVIES_DF[_MOVIES_DF["movieId"].astype(int).isin(ids)].copy()
    recs_df = _merge_links(recs_df)

    explanation = "Phim tương tự dựa trên thể loại và nội dung."
    return RecResult(mode="content", explanation=explanation, recs_df=recs_df)


def recommend_for_you(user_id: int, top_k: int = 10, like_threshold: float = 4.0) -> RecResult:
    """
    LOGGED USER: Simple 2-bucket strategy
    
    Rule 1: < 10 ratings → Content-Based
    Rule 2: ≥ 10 ratings → ItemKNN
    
    That's it. No hybrid. No complexity.
    """
    _ensure_init()
    uid = int(user_id)
    n = _user_rating_count(uid)

    # ========== BUCKET 1: Cold-start (< 10 ratings) ==========
    if n < MIN_RATINGS_FOR_COLLAB:
        seed_ids = build_user_seed_movies(uid, like_threshold=like_threshold, max_seeds=5)
        
        if not seed_ids:
            return RecResult(
                mode="content",
                explanation=f"Bạn mới có {n} ratings. Hãy rate thêm phim để nhận gợi ý cá nhân hoá!",
                recs_df=_MOVIES_DF.iloc[0:0],
            )
        
        # Build content profile
        vecs = []
        for mid in seed_ids:
            v = _CB.get_vector(int(mid))
            if v is not None:
                vecs.append(v)

        if not vecs:
            return RecResult(
                mode="content",
                explanation="Không tạo được hồ sơ từ lịch sử của bạn.",
                recs_df=_MOVIES_DF.iloc[0:0],
            )

        profile = vecs[0] if len(vecs) == 1 else vstack(vecs).mean(axis=0)
        sims = cosine_similarity(profile, _X).ravel()

        # Remove seen
        ratings = load_ratings()
        seen = set(ratings[ratings["userId"].astype(int) == uid]["movieId"].astype(int).tolist())
        id_to_idx = {int(mid): i for i, mid in enumerate(_MOVIES_DF["movieId"].astype(int).tolist())}
        for mid in seen:
            if mid in id_to_idx:
                sims[id_to_idx[mid]] = -1e9

        top_idx = sims.argsort()[::-1][:top_k]
        ids = _MOVIES_DF.iloc[top_idx]["movieId"].astype(int).tolist()

        recs_df = _MOVIES_DF[_MOVIES_DF["movieId"].astype(int).isin(ids)].copy()
        recs_df = _merge_links(recs_df)

        explanation = explain_cbf_from_seeds(seed_ids, _MOVIES_DF)
        return RecResult(mode="content", explanation=explanation, recs_df=recs_df)

    # ========== BUCKET 2: Warm-start (≥ 10 ratings) ==========
    else:
        ids = _KNN.recommend_for_user(uid, top_k=top_k)
        
        if not ids:
            return RecResult(
                mode="collab",
                explanation="Không đủ dữ liệu để tạo gợi ý.",
                recs_df=_MOVIES_DF.iloc[0:0],
            )
        
        recs_df = _MOVIES_DF[_MOVIES_DF["movieId"].astype(int).isin(ids)].copy()
        recs_df = _merge_links(recs_df)
        
        explanation = "Gợi ý dựa trên hành vi của những người dùng có sở thích giống bạn."
        return RecResult(mode="collab", explanation=explanation, recs_df=recs_df)