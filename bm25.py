"""Sparse-matrix BM25 with grid-searchable k1 / b (paper Section 2.2)."""
import numpy as np
import scipy.sparse as sp

from .data import tokenize


class BM25:
    def __init__(self, docs):
        self.n_docs = len(docs)
        vocab = {}
        rows, cols, vals = [], [], []
        self.doc_len = np.zeros(self.n_docs, dtype=np.float64)
        for d, text in enumerate(docs):
            toks = tokenize(text)
            self.doc_len[d] = len(toks)
            counts = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                if t not in vocab:
                    vocab[t] = len(vocab)
                rows.append(vocab[t])
                cols.append(d)
                vals.append(c)
        self.vocab = vocab
        self.n_terms = len(vocab)
        self.tf = sp.csr_matrix(
            (np.asarray(vals, dtype=np.float64), (rows, cols)),
            shape=(self.n_terms, self.n_docs),
        )
        df = np.asarray((self.tf > 0).sum(axis=1)).ravel()
        self.idf = np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
        self.avg_len = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.k1 = None
        self.b = None
        self.W = None

    def set_params(self, k1, b):
        if self.k1 == k1 and self.b == b:
            return
        self.k1, self.b = k1, b
        norm = k1 * (1.0 - b + b * self.doc_len / max(self.avg_len, 1e-9))
        tf = self.tf.tocoo()
        data = self.idf[tf.row] * tf.data * (k1 + 1.0) / (tf.data + norm[tf.col])
        self.W = sp.csr_matrix((data, (tf.row, tf.col)), shape=self.tf.shape)

    def _query_matrix(self, queries):
        rows, cols, vals = [], [], []
        for q, text in enumerate(queries):
            seen = set()
            for t in tokenize(text):
                j = self.vocab.get(t)
                if j is None or j in seen:
                    continue
                seen.add(j)
                rows.append(q)
                cols.append(j)
                vals.append(1.0)
        return sp.csr_matrix(
            (np.asarray(vals, dtype=np.float64), (rows, cols)),
            shape=(len(queries), self.n_terms),
        )

    def score_all(self, queries, chunk=512):
        Q = self._query_matrix(queries)
        out = np.empty((len(queries), self.n_docs), dtype=np.float32)
        for s in range(0, len(queries), chunk):
            out[s : s + chunk] = (Q[s : s + chunk] @ self.W).toarray()
        return out

    def search(self, queries, topk, chunk=512):
        Q = self._query_matrix(queries)
        k = min(topk, self.n_docs)
        idx = np.empty((len(queries), k), dtype=np.int32)
        sc = np.empty((len(queries), k), dtype=np.float32)
        for s in range(0, len(queries), chunk):
            block = (Q[s : s + chunk] @ self.W).toarray()
            part = np.argpartition(-block, k - 1, axis=1)[:, :k]
            rows = np.arange(block.shape[0])[:, None]
            order = np.argsort(-block[rows, part], axis=1)
            pi = np.take_along_axis(part, order, axis=1)
            idx[s : s + block.shape[0]] = pi
            sc[s : s + block.shape[0]] = block[rows, pi]
        return idx, sc