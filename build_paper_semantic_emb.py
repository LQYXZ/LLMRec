# src/aminer/build_paper_semantic_emb.py
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from aminer_parsers import load_papers_json

# === 自动推断项目根目录 ===
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))

RAW_PAPER_JSON = os.path.join(
    PROJECT_ROOT, "data", "raw", "aminer", "Aminer(final)", "Aminer-paper(final).json"
)
PAPER_IDS_NPY = os.path.join(
    PROJECT_ROOT, "data", "intermediate", "aminer", "paper_ids.npy"
)
OUT_NPY = os.path.join(
    PROJECT_ROOT, "data", "embeddings", "aminer", "semantic", "paper_text_emb_v2.npy"
)

# === 全局 encoder（懒加载，避免重复初始化） ===
_ENCODER = None

def get_encoder():
    global _ENCODER
    if _ENCODER is None:
        # 你可以换成别的模型，比如 "all-mpnet-base-v2"
        _ENCODER = SentenceTransformer("all-MiniLM-L6-v2")
    return _ENCODER


def encode_text_batch(text_list, batch_size=256):
    """
    输入: List[str]
    输出: np.ndarray, 形状 (N, d)
    """
    encoder = get_encoder()
    emb = encoder.encode(
        text_list,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    return emb.astype("float32")


def build_paper_text_emb():
    print("PROJECT_ROOT    =", PROJECT_ROOT)
    print("RAW_PAPER_JSON  =", RAW_PAPER_JSON)
    print("PAPER_IDS_NPY   =", PAPER_IDS_NPY)
    print("OUT_NPY         =", OUT_NPY)

    papers = load_papers_json(RAW_PAPER_JSON)
    paper_ids = np.load(PAPER_IDS_NPY, allow_pickle=True)

    texts = []
    for pid in paper_ids:
        pid = str(pid)
        info = papers.get(pid, None)
        if info is None:
            # 若该 paper 没在 final json 里，就给一个兜底文本
            text = f"Paper ID {pid}"
        else:
            title = info["title"]
            abstract = info["abstract"]
            venue = info["venue"]
            year = info["year"]
            authors = info["authors"]
            text = (
                f"Title: {title} [SEP] "
                f"Abstract: {abstract} [SEP] "
                f"Venue: {venue} [SEP] "
                f"Year: {year} [SEP] "
                f"Authors: {authors}"
            )
        texts.append(text)

    print("总论文数 =", len(texts))
    emb = encode_text_batch(texts, batch_size=256)
    os.makedirs(os.path.dirname(OUT_NPY), exist_ok=True)
    np.save(OUT_NPY, emb)
    print("saved:", OUT_NPY, emb.shape)


if __name__ == "__main__":
    build_paper_text_emb()
