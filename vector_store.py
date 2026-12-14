"""Semantic search over a chat: conversation chunks embedded into ChromaDB.

Single messages are too short to embed well ("haan", "ok done"), so the chat is
cut into windows of consecutive messages and each window is one document. A big
export can have 200k messages; embedding all of it on upload would be slow and
cost API quota, so at most ``MAX_CHUNKS`` windows are embedded, spread evenly
across the whole chat. The index lives in memory for the session only.

In privacy mode the window text is redacted *before* it is embedded, because
the embedding call sends it to the Gemini API too.
"""

import uuid

import helper

EMBED_MODEL = 'gemini-embedding-001'
EMBED_DIM = 768
CHUNK_SIZE = 8          # messages per window
MAX_CHUNKS = 1500
BATCH = 100             # texts per embedding request


def gemini_embedder(client, model=EMBED_MODEL, dim=EMBED_DIM):
    """embed(texts, task) using the google-genai client the chatbot already holds."""
    from google.genai import types

    def embed(texts, task):
        vectors = []
        for start in range(0, len(texts), BATCH):
            result = client.models.embed_content(
                model=model,
                contents=texts[start:start + BATCH],
                config=types.EmbedContentConfig(task_type=task,
                                                output_dimensionality=dim),
            )
            vectors.extend(list(e.values) for e in result.embeddings)
        return vectors

    return embed


def chunk_rows(df, size=CHUNK_SIZE, max_chunks=MAX_CHUNKS):
    """(start, end) row ranges of conversation windows worth embedding."""
    useful = ((df['user'] != 'group_notification')
              & ~df['message'].str.contains(helper.MEDIA_RE, na=False)).tolist()
    windows = []
    for start in range(0, len(df), size):
        end = min(len(df), start + size) - 1
        if sum(useful[start:end + 1]) >= 2:
            windows.append((start, end))
    step = max(1, -(-len(windows) // max_chunks))   # ceil division
    return windows[::step][:max_chunks]


class VectorStore:
    """An in-memory Chroma collection of chat windows.

    ``embed(texts, task)`` returns one vector per text; ``task`` is the Gemini
    task type (RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY) -- asymmetric embeddings
    work better for short questions against longer passages.
    """

    def __init__(self, embed):
        self.embed = embed
        self.ready = False
        self.size = 0
        self._collection = None

    def build(self, df, redact=None, label=None):
        import chromadb

        redact = redact or (lambda text: text)
        label = label or (lambda user: user)
        windows = chunk_rows(df)
        if not windows:
            return self

        users = df['user'].astype(str).tolist()
        messages = df['message'].astype(str).tolist()
        docs = [redact('\n'.join('%s: %s' % (label(users[i]), messages[i].strip())
                                 for i in range(s, e + 1)))
                for s, e in windows]
        vectors = self.embed(docs, 'RETRIEVAL_DOCUMENT')

        client = chromadb.EphemeralClient()
        self._collection = client.create_collection(
            'chat_' + uuid.uuid4().hex, metadata={'hnsw:space': 'cosine'})
        self._collection.add(
            ids=[str(n) for n in range(len(docs))],
            embeddings=vectors,
            documents=docs,
            metadatas=[{'start': s, 'end': e} for s, e in windows],
        )
        self.size = len(docs)
        self.ready = True
        return self

    def query(self, text, k=6):
        if not self.ready:
            return []
        vector = self.embed([text], 'RETRIEVAL_QUERY')[0]
        result = self._collection.query(query_embeddings=[vector],
                                        n_results=min(k, self.size))
        return [{'start': int(meta['start']), 'end': int(meta['end']),
                 'similarity': 1.0 - float(dist)}
                for meta, dist in zip(result['metadatas'][0], result['distances'][0])]
