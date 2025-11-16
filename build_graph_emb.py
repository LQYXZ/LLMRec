# src/aminer/build_graph_emb.py
"""
根据 AMiner 原始数据重新生成图嵌入（作者 + 论文）

依赖:
    pip install networkx gensim

输出:
    data/embeddings/aminer/graph/author_graph_emb_filtered.npy
    data/embeddings/aminer/graph/paper_graph_emb.npy
"""

import os
import random
from collections import defaultdict

import numpy as np
import networkx as nx
from gensim.models import Word2Vec

from aminer_parsers import load_author2paper, load_coauthor, load_authors_json, load_papers_json


# ========== 路径配置（自动推断项目根目录） ==========

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))

RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "aminer")
INTER_DIR = os.path.join(PROJECT_ROOT, "data", "intermediate", "aminer")
EMB_GRAPH_DIR = os.path.join(PROJECT_ROOT, "data", "embeddings", "aminer", "graph")

AUTHOR_IDS_NPY = os.path.join(INTER_DIR, "author_ids_filtered.npy")
PAPER_IDS_NPY = os.path.join(INTER_DIR, "paper_ids.npy")

A2P_TXT = os.path.join(RAW_DIR, "AMiner-Author2Paper.txt")
COAUTHOR_TXT = os.path.join(RAW_DIR, "AMiner-Coauthor.txt")
AUTHOR_JSON = os.path.join(RAW_DIR, "Aminer-Author.json")
PAPER_JSON = os.path.join(RAW_DIR, "Aminer(final)", "Aminer-paper(final).json")

OUT_AUTHOR_GRAPH = os.path.join(EMB_GRAPH_DIR, "author_graph_emb_filtered.npy")
OUT_PAPER_GRAPH = os.path.join(EMB_GRAPH_DIR, "paper_graph_emb.npy")


# ========== Node2Vec 超参数 ==========

EMB_DIM = 128
WALK_LENGTH = 40
NUM_WALKS_PER_NODE = 10
WINDOW_SIZE = 10
WORKERS = 4
EPOCHS = 5
P = 1.0   # 这里简单用无偏随机游走，不做二阶 Node2Vec p/q 控制
Q = 1.0


# ========== 构图 ==========

def build_hetero_graph():
    """
    构建一个包含作者 & 论文的无向图：
        节点：
            作者: 以其 author_id 字符串为节点名 (例如 "1034146", "#1355779")
            论文: 以 "P_{paper_id}" 为节点名 (例如 "P_381617")
        边：
            作者–作者: 来自 AMiner-Coauthor.txt
            作者–论文: 来自 AMiner-Author2Paper.txt
    """
    print("加载 Author2Paper / Coauthor / JSON 元信息，构建图 ...")

    a2p, p2a = load_author2paper(A2P_TXT)
    co_edges = load_coauthor(COAUTHOR_TXT)
    authors_json = load_authors_json(AUTHOR_JSON)
    papers_json = load_papers_json(PAPER_JSON)

    G = nx.Graph()

    # 1) 作者–作者边（共著）
    for a, b, w in co_edges:
        a = str(a)
        b = str(b)
        if a == "" or b == "":
            continue
        G.add_edge(a, b, weight=w)

    print("  共著边数:", G.number_of_edges())

    # 2) 作者–论文边（撰写）
    num_a2p_edges = 0
    for author_id, paper_ids in a2p.items():
        author_id = str(author_id)
        for pid in paper_ids:
            pid = str(pid)
            # 用 "P_" 前缀区分论文节点
            paper_node = f"P_{pid}"
            G.add_edge(author_id, paper_node, weight=1.0)
            num_a2p_edges += 1

    print("  作者-论文边数:", num_a2p_edges)
    print("  总节点数:", G.number_of_nodes())
    print("  总边数:", G.number_of_edges())

    return G


# ========== 简单随机游走（近似 Node2Vec） ==========

def generate_random_walks(G, walk_length=WALK_LENGTH, num_walks=NUM_WALKS_PER_NODE):
    """
    在图上生成随机游走序列（简单一阶随机游走）。
    如果你后续想要真正的 Node2Vec p/q，可以再扩展。
    """
    nodes = list(G.nodes())
    walks = []
    for _ in range(num_walks):
        random.shuffle(nodes)
        for start in nodes:
            walk = [start]
            current = start
            for _ in range(walk_length - 1):
                neighbors = list(G.neighbors(current))
                if not neighbors:
                    break
                current = random.choice(neighbors)
                walk.append(current)
            walks.append(walk)
    print("  总随机游走条数:", len(walks))
    return walks


# ========== 训练 Word2Vec 得到节点嵌入 ==========

def train_node2vec_embeddings(walks, dim=EMB_DIM, window=WINDOW_SIZE,
                              workers=WORKERS, epochs=EPOCHS):
    """
    用 Word2Vec 在随机游走序列上训练节点向量
    """
    print("训练 Word2Vec 作为 Node2Vec 嵌入 ...")
    model = Word2Vec(
        sentences=walks,
        vector_size=dim,
        window=window,
        min_count=0,
        sg=1,           # skip-gram
        workers=workers,
        epochs=epochs,
    )
    print("  词表大小(节点数):", len(model.wv))
    return model


# ========== 导出作者 & 论文嵌入 ==========

def export_embeddings(model):
    """
    按 author_ids_filtered.npy / paper_ids.npy 的顺序导出嵌入矩阵
    """
    os.makedirs(EMB_GRAPH_DIR, exist_ok=True)

    author_ids = np.load(AUTHOR_IDS_NPY, allow_pickle=True)
    paper_ids = np.load(PAPER_IDS_NPY, allow_pickle=True)

    dim = model.vector_size

    author_emb = np.zeros((len(author_ids), dim), dtype=np.float32)
    paper_emb = np.zeros((len(paper_ids), dim), dtype=np.float32)

    missing_authors = 0
    missing_papers = 0

    # 作者：节点名就是 author_id 本身
    for i, aid in enumerate(author_ids):
        key = str(aid)
        if key in model.wv:
            author_emb[i] = model.wv[key]
        else:
            # 对于游走中从未出现的作者，给一个小的随机向量
            author_emb[i] = np.random.normal(scale=0.01, size=(dim,))
            missing_authors += 1

    # 论文：节点名是 "P_{paper_id}"
    for i, pid in enumerate(paper_ids):
        key = f"P_{pid}"
        if key in model.wv:
            paper_emb[i] = model.wv[key]
        else:
            paper_emb[i] = np.random.normal(scale=0.01, size=(dim,))
            missing_papers += 1

    np.save(OUT_AUTHOR_GRAPH, author_emb)
    np.save(OUT_PAPER_GRAPH, paper_emb)

    print("author_graph_emb_filtered.npy ->", OUT_AUTHOR_GRAPH, author_emb.shape,
          "缺失作者节点数 =", missing_authors)
    print("paper_graph_emb.npy          ->", OUT_PAPER_GRAPH, paper_emb.shape,
          "缺失论文节点数 =", missing_papers)


# ========== 主流程 ==========

def main():
    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("RAW_DIR      =", RAW_DIR)
    print("INTER_DIR    =", INTER_DIR)
    print("EMB_GRAPH_DIR=", EMB_GRAPH_DIR)

    # 1) 构图
    G = build_hetero_graph()

    # 2) 生成随机游走
    print("\n生成随机游走 ...")
    walks = generate_random_walks(G)

    # 3) 训练 Node2Vec (Word2Vec)
    print("\n开始训练节点嵌入 ...")
    model = train_node2vec_embeddings(walks)

    # 4) 导出嵌入矩阵
    print("\n导出作者 & 论文嵌入 ...")
    export_embeddings(model)

    print("\n图嵌入生成完成。")


if __name__ == "__main__":
    main()
