# src/aminer/debug_id_alignment.py
import os
import numpy as np


def main():
    # ---------- Authors ----------
    author_ids = np.load(
        os.path.join("data", "intermediate", "aminer", "author_ids_filtered.npy"),
        allow_pickle=True,
    )
    author_graph = np.load(
        os.path.join("data", "embeddings", "aminer", "graph", "author_graph_emb_filtered.npy")
    )
    author_sem = np.load(
        os.path.join("data", "embeddings", "aminer", "semantic", "author_semantic_emb_v2.npy")
    )
    author_fused = np.load(
        os.path.join("data", "embeddings", "aminer", "fused", "author_fused_emb_v2.npy")
    )

    print("=== Authors ===")
    print("author_ids:", author_ids.shape)
    print("author_graph:", author_graph.shape)
    print("author_sem:", author_sem.shape)
    print("author_fused:", author_fused.shape)

    assert len(author_ids) == author_graph.shape[0] == author_sem.shape[0] == author_fused.shape[0], \
        "作者行数不一致，说明真的有 ID 错位"

    for idx in [0, 1, 2, 123, 4567]:
        if idx >= len(author_ids):
            continue
        aid = author_ids[idx]
        print(f"\n[Author idx={idx}] id={aid}")
        print("  graph_norm =", float(np.linalg.norm(author_graph[idx])))
        print("  sem_norm   =", float(np.linalg.norm(author_sem[idx])))
        print("  fused_norm =", float(np.linalg.norm(author_fused[idx])))

    # ---------- Papers ----------
    paper_ids = np.load(
        os.path.join("data", "intermediate", "aminer", "paper_ids.npy"),
        allow_pickle=True,
    )
    paper_txt = np.load(
        os.path.join("data", "embeddings", "aminer", "semantic", "paper_text_emb_v2.npy")
    )
    paper_graph = np.load(
        os.path.join("data", "embeddings", "aminer", "graph", "paper_graph_emb.npy")
    )
    paper_fused = np.load(
        os.path.join("data", "embeddings", "aminer", "fused", "paper_fused_emb_v2.npy")
    )

    print("\n=== Papers ===")
    print("paper_ids:", paper_ids.shape)
    print("paper_txt:", paper_txt.shape)
    print("paper_graph:", paper_graph.shape)
    print("paper_fused:", paper_fused.shape)

    assert len(paper_ids) == paper_txt.shape[0] == paper_graph.shape[0] == paper_fused.shape[0], \
        "论文行数不一致，说明有错位"

    for idx in [0, 1, 2, 123, 4567]:
        if idx >= len(paper_ids):
            continue
        pid = paper_ids[idx]
        print(f"\n[Paper idx={idx}] id={pid}")
        print("  txt_norm   =", float(np.linalg.norm(paper_txt[idx])))
        print("  graph_norm =", float(np.linalg.norm(paper_graph[idx])))
        print("  fused_norm =", float(np.linalg.norm(paper_fused[idx])))


if __name__ == "__main__":
    main()
