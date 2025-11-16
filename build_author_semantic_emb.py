# src/aminer/build_author_semantic_emb.py
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from aminer_parsers import load_authors_json, load_papers_json, load_author2paper

# === 自动推断项目根目录 ===
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))

RAW_DIR      = os.path.join(PROJECT_ROOT, "data", "raw", "aminer")
AUTHOR_JSON  = os.path.join(RAW_DIR, "Aminer-Author.json")
PAPER_JSON   = os.path.join(RAW_DIR, "Aminer(final)", "Aminer-paper(final).json")
A2P_TXT      = os.path.join(RAW_DIR, "AMiner-Author2Paper.txt")

AUTHOR_IDS_NPY = os.path.join(
    PROJECT_ROOT, "data", "intermediate", "aminer", "author_ids_filtered.npy"
)
OUT_NPY = os.path.join(
    PROJECT_ROOT, "data", "embeddings", "aminer", "semantic", "author_semantic_emb_v2.npy"
)

TOP_K_PAPERS = 10  # 每个作者最多拼接多少篇代表论文

# === 全局 encoder（和论文那边用同一个模型） ===
_ENCODER = None

def get_encoder():
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = SentenceTransformer("all-MiniLM-L6-v2")
    return _ENCODER


def encode_text_batch(text_list, batch_size=256):
    encoder = get_encoder()
    emb = encoder.encode(
        text_list,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    return emb.astype("float32")


def build_author_text_emb():
    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("AUTHOR_JSON  =", AUTHOR_JSON)
    print("PAPER_JSON   =", PAPER_JSON)
    print("A2P_TXT      =", A2P_TXT)
    print("AUTHOR_IDS   =", AUTHOR_IDS_NPY)
    print("OUT_NPY      =", OUT_NPY)

    authors = load_authors_json(AUTHOR_JSON)
    papers  = load_papers_json(PAPER_JSON)
    a2p, _  = load_author2paper(A2P_TXT)

    author_ids = np.load(AUTHOR_IDS_NPY, allow_pickle=True)

    texts = []
    for aid in author_ids:
        aid = str(aid)
        ainfo = authors.get(aid, {})
        name = ainfo.get("name", "")
        interests = ainfo.get("interests", "")
        publish = ainfo.get("publish", 0)

        # 代表论文（标题 + venue + 年份）
        paper_ids = a2p.get(aid, [])
        rep_titles = []
        for pid in paper_ids[:TOP_K_PAPERS]:
            pinfo = papers.get(str(pid), None)
            if pinfo is None:
                continue
            rep_titles.append(f"{pinfo['title']} ({pinfo['venue']}, {pinfo['year']})")

        rep_text = "; ".join(rep_titles)

        text = (
            f"Author: {name} [SEP] "
            f"Publications: {publish} [SEP] "
            f"Research interests: {interests} [SEP] "
            f"Representative papers: {rep_text}"
        )
        texts.append(text)

    print("总作者数 =", len(texts))
    emb = encode_text_batch(texts, batch_size=256)
    os.makedirs(os.path.dirname(OUT_NPY), exist_ok=True)
    np.save(OUT_NPY, emb)
    print("saved:", OUT_NPY, emb.shape)


if __name__ == "__main__":
    build_author_text_emb()
