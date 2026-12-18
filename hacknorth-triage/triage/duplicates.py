"""Agent 3: duplicate / repeat-complaint detection with multilingual embeddings.

Backend "e5": intfloat/multilingual-e5-small via sentence-transformers (needs internet once to download).
Backend "tfidf": character n-gram TF-IDF fallback so the project runs offline. It matches same-language
paraphrases well but CANNOT match across languages - that is exactly what the e5 backend fixes.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

E5_NAME = "intfloat/multilingual-e5-small"
DEFAULT_THRESHOLD = {"e5": 0.90, "tfidf": 0.40}


class Embedder:
    def __init__(self, backend="auto", model_name=E5_NAME):
        self.backend, self.model = None, None
        if backend in ("auto", "e5"):
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(model_name)
                self.backend = "e5"
            except Exception:
                if backend == "e5":
                    raise
        self.backend = self.backend or "tfidf"
        self.vec = None

    def fit(self, texts):
        if self.backend == "tfidf":
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(texts)

    def encode(self, texts):
        texts = list(texts)
        if self.backend == "e5":      # e5 expects a "query: " prefix for symmetric similarity
            return self.model.encode([f"query: {t}" for t in texts], normalize_embeddings=True)
        return self.vec.transform(texts).toarray()


class DuplicateIndex:
    """Similarity is text similarity gated by location: two petitions can only be repeats of each other
    when they are about the same area (an unknown area never blocks a match)."""

    UNKNOWN = {"", "Unspecified", None}

    def __init__(self, embedder: Embedder, threshold=None):
        self.embedder = embedder
        self.threshold = threshold if threshold is not None else DEFAULT_THRESHOLD[embedder.backend]
        self.ids, self.areas, self.M = [], [], None

    def build(self, ids, texts, areas=None):
        texts = list(texts)
        self.ids = list(ids)
        self.areas = list(areas) if areas is not None else [None] * len(texts)
        self.embedder.fit(texts)
        self.M = self.embedder.encode(texts)
        return self

    def clone(self):
        new = DuplicateIndex(self.embedder, self.threshold)
        new.ids, new.areas, new.M = list(self.ids), list(self.areas), self.M.copy()
        return new

    def add(self, pid, text, area=None):
        self.M = np.vstack([self.M, self.embedder.encode([text])])
        self.ids.append(pid)
        self.areas.append(area)

    def _gate(self, area, areas):
        """Boolean mask: True where the candidate is in a compatible area."""
        a = np.array([x if x not in self.UNKNOWN else "" for x in areas], dtype=object)
        if area in self.UNKNOWN:
            return np.ones(len(a), dtype=bool)
        return (a == area) | (a == "")

    def query(self, text, k=5, exclude_id=None, area=None):
        sims = self.M @ self.embedder.encode([text])[0]
        sims = np.where(self._gate(area, self.areas), sims, 0.0)
        out = [(self.ids[i], float(sims[i])) for i in np.argsort(-sims) if self.ids[i] != exclude_id]
        return out[:k]

    def sim_matrix(self):
        S = self.M @ self.M.T
        a = np.array([x if x not in self.UNKNOWN else "" for x in self.areas], dtype=object)
        same = (a[:, None] == a[None, :]) | (a[:, None] == "") | (a[None, :] == "")
        return np.where(same, S, 0.0)

    def clusters(self):
        """Single-linkage clusters: petitions joined when similarity >= threshold."""
        _, labels = connected_components(csr_matrix(self.sim_matrix() >= self.threshold), directed=False)
        return labels
