# import os
# from pathlib import Path
# import hashlib
# import json
# from functools import lru_cache
# from langchain_core.documents import Document
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings
# from langchain_community.vectorstores import FAISS
# import pickle
# import faiss
# import numpy as np
#
# # Путь к файлу с хешем рядом с индексом
#
#
# BASE_DIR: Path = Path(__file__).resolve().parent
# KB_TEXT_PATH: Path = BASE_DIR / "kb" / "knowledge_base.txt"
# FAISS_INDEX_DIR: Path = BASE_DIR / "kb" / "faiss_index"
# HASH_FILE = FAISS_INDEX_DIR / "kb_hash.json"
#
# def _calculate_file_hash(file_path: Path) -> str:
#     """Вычисляет MD5-хеш файла."""
#     hasher = hashlib.md5()
#     with open(file_path, "rb") as f:
#         for chunk in iter(lambda: f.read(4096), b""):
#             hasher.update(chunk)
#     return hasher.hexdigest()
#
#
# def _load_saved_hash() -> str | None:
#     """Читает сохранённый хеш из JSON-файла."""
#     if not HASH_FILE.exists():
#         return None
#     try:
#         with open(HASH_FILE, "r", encoding="utf-8") as f:
#             data = json.load(f)
#             return data.get("hash")
#     except (json.JSONDecodeError, OSError):
#         return None
#
#
# def _save_hash(file_hash: str) -> None:
#     """Сохраняет актуальный хеш в JSON-файл."""
#     FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
#     with open(HASH_FILE, "w", encoding="utf-8") as f:
#         json.dump({"hash": file_hash}, f, ensure_ascii=False, indent=2)
#
#
#
# def _load_kb_text() -> str:
#     return KB_TEXT_PATH.read_text(encoding="utf-8")
#
#
# def _split_text_to_documents(text: str) -> list[Document]:
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=1024,
#         chunk_overlap=1,
#     )
#     chunks = splitter.split_text(text)
#     documents: list[Document] = []
#     for chunk in chunks:
#         documents.append(Document(page_content=chunk, metadata={"source": "knowledge_base"}))
#
#     return documents
#
#
# def _build_embeddings() -> OpenAIEmbeddings:
#     embeddings_model = os.getenv("EMBEDDINGS_MODEL", "text-embedding-3-small")
#     return OpenAIEmbeddings(model=embeddings_model)
#
#
# def build_and_save_faiss_index() -> FAISS:
#     print("Перестраиваю векторный индекс FAISS из актуальной базы знаний...")
#
#     kb_text = _load_kb_text()
#
#     documents = _split_text_to_documents(kb_text)
#
#     embeddings = _build_embeddings()
#     db_index = FAISS.from_documents(documents, embeddings)
#
#     FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
#
#     # Сохраняем индекс и метаданные средствами Python (обход бага FAISS с кириллицей)
#     index_bytes = faiss.serialize_index(db_index.index)
#     with open(FAISS_INDEX_DIR / "index.faiss", "wb") as f:
#         f.write(index_bytes)
#
#     with open(FAISS_INDEX_DIR / "index.pkl", "wb") as f:
#         pickle.dump((db_index.docstore, db_index.index_to_docstore_id), f)
#
#     current_hash = _calculate_file_hash(KB_TEXT_PATH)  # <-- Укажите вашу переменную пути к knowledge_base.txt
#     _save_hash(current_hash)
#
#     print("Индекс FAISS успешно обновлён и сохранён.")
#     return db_index
#
#
# def get_db_index() -> FAISS:
#     global _cached_index
#
#     current_hash = _calculate_file_hash(KB_TEXT_PATH)
#
#     # 1. Если индекс уже в памяти и файл не менялся — возвращаем мгновенно
#     if _cached_index is not None and _cached_index[0] == current_hash:
#         return _cached_index
#
#     saved_hash = _load_saved_hash()
#     index_file = FAISS_INDEX_DIR / "index.faiss"
#     pkl_file = FAISS_INDEX_DIR / "index.pkl"
#
#     if index_file.exists() and pkl_file.exists():
#         embeddings = _build_embeddings()
#
#         # Читаем индекс средствами Python, обходя баг FAISS с кириллицей
#         with open(index_file, "rb") as f:
#             index_bytes = np.frombuffer(f.read(), dtype=np.uint8)
#         index = faiss.deserialize_index(index_bytes)
#
#         with open(pkl_file, "rb") as f:
#             docstore, index_to_docstore_id = pickle.load(f)
#
#         db_index = FAISS(
#             embedding_function=embeddings,
#             index=index,
#             docstore=docstore,
#             index_to_docstore_id=index_to_docstore_id,
#         )
#         _cached_index = (current_hash, db_index)
#         return db_index
#
#     db_index = build_and_save_faiss_index()
#     _cached_index = (current_hash, db_index)
#     return db_index
#
#
#
# def find_relevant_snippets(query: str, k: int = 4) -> str:
#     db_index = get_db_index()
#     docs = db_index.similarity_search(query, k=k)
#     snippets: list[str] = []
#     for doc in docs:
#         snippets.append(doc.page_content.strip())
#
#     return "\n\n---\n\n".join(snippets)

import os
import hashlib
import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

BASE_DIR: Path = Path(__file__).resolve().parent
KB_TEXT_PATH: Path = BASE_DIR / "kb" / "knowledge_base.txt"
FAISS_INDEX_DIR: Path = BASE_DIR / "kb" / "faiss_index"
HASH_FILE: Path = FAISS_INDEX_DIR / "kb_hash.json"

# Кэш в оперативной памяти: (хеш_файла, объект_FAISS)
_cached_index: tuple[str, FAISS] | None = None


def _calculate_file_hash(file_path: Path) -> str:
    """Вычисляет MD5-хеш файла."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_saved_hash() -> str | None:
    """Читает сохранённый хеш из JSON-файла."""
    if not HASH_FILE.exists():
        return None
    try:
        with open(HASH_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("hash")
    except (json.JSONDecodeError, OSError):
        return None


def _save_hash(file_hash: str) -> None:
    """Сохраняет актуальный хеш в JSON-файл."""
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with open(HASH_FILE, "w", encoding="utf-8") as f:
        json.dump({"hash": file_hash}, f, ensure_ascii=False, indent=2)


def _load_kb_text() -> str:
    return KB_TEXT_PATH.read_text(encoding="utf-8")


def _split_text_to_documents(text: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1024,
        chunk_overlap=1,
    )
    chunks = splitter.split_text(text)
    documents: list[Document] = []
    for chunk in chunks:
        documents.append(Document(page_content=chunk, metadata={"source": "knowledge_base"}))

    return documents


def _build_embeddings() -> OpenAIEmbeddings:
    embeddings_model = os.getenv("EMBEDDINGS_MODEL", "text-embedding-3-small")
    return OpenAIEmbeddings(model=embeddings_model)


def build_and_save_faiss_index() -> FAISS:
    print("Перестраиваю векторный индекс FAISS из актуальной базы знаний...")

    kb_text = _load_kb_text()
    documents = _split_text_to_documents(kb_text)

    embeddings = _build_embeddings()
    db_index = FAISS.from_documents(documents, embeddings)

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Сохраняем индекс и метаданные средствами Python (обход бага FAISS с кириллицей)
    index_bytes = faiss.serialize_index(db_index.index)
    with open(FAISS_INDEX_DIR / "index.faiss", "wb") as f:
        f.write(index_bytes)

    with open(FAISS_INDEX_DIR / "index.pkl", "wb") as f:
        pickle.dump((db_index.docstore, db_index.index_to_docstore_id), f)

    current_hash = _calculate_file_hash(KB_TEXT_PATH)
    _save_hash(current_hash)

    print("Индекс FAISS успешно обновлён и сохранён.")
    return db_index


def get_db_index() -> FAISS:
    global _cached_index

    current_hash = _calculate_file_hash(KB_TEXT_PATH)

    # 1. Если индекс уже в памяти и файл не менялся — возвращаем мгновенно
    if _cached_index is not None and _cached_index[0] == current_hash:
        return _cached_index[1]

    saved_hash = _load_saved_hash()
    index_file = FAISS_INDEX_DIR / "index.faiss"
    pkl_file = FAISS_INDEX_DIR / "index.pkl"

    # 2. Если индекс на диске есть и хеш совпадает с текущим файлом — загружаем
    if index_file.exists() and pkl_file.exists() and saved_hash == current_hash:
        embeddings = _build_embeddings()

        with open(index_file, "rb") as f:
            index_bytes = np.frombuffer(f.read(), dtype=np.uint8)
        index = faiss.deserialize_index(index_bytes)

        with open(pkl_file, "rb") as f:
            docstore, index_to_docstore_id = pickle.load(f)

        db_index = FAISS(
            embedding_function=embeddings,
            index=index,
            docstore=docstore,
            index_to_docstore_id=index_to_docstore_id,
        )
        _cached_index = (current_hash, db_index)
        return db_index

    # 3. Иначе пересоздаём индекс и обновляем хеш
    db_index = build_and_save_faiss_index()
    _cached_index = (current_hash, db_index)
    return db_index


def find_relevant_snippets(query: str, k: int = 4) -> str:
    db_index = get_db_index()
    docs = db_index.similarity_search(query, k=k)
    snippets: list[str] = []
    for doc in docs:
        snippets.append(doc.page_content.strip())

    return "\n\n---\n\n".join(snippets)
