# src/aminer/build_graph_emb_light.py
"""
轻量版图嵌入：根据当前的 author_ids_filtered.npy / paper_ids.npy + AMiner 原始数据，
重新生成图嵌入（作者 + 论文），使用 Node2Vec 风格随机游走 + Word2Vec。

依赖:
    pip install networkx gensim
"""

import os
import random
from collections import defaultdict

import numpy as np
import networkx as nx
from gensim.models import Word2Vec

from aminer_parsers import load_author2paper, load_coauthor


# ========== 路径配置（自动推断项目根目录） ==========

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))

RAW_DIR       = os.path.join(PROJECT_ROOT, "data", "raw", "aminer")
INTER_DIR     = os.path.join(PROJECT_ROOT, "data", "intermediate", "aminer")
EMB_GRAPH_DIR = os.path.join(PROJECT_ROOT, "data", "embeddings", "aminer", "graph")

AUTHOR_IDS_NPY = os.path.join(INTER_DIR, "author_ids_filtered.npy")
PAPER_IDS_NPY  = os.path.join(INTER_DIR, "paper_ids.npy")

A2P_TXT      = os.path.join(RAW_DIR, "AMiner-Author2Paper.txt")
COAUTHOR_TXT = os.path.join(RAW_DIR, "AMiner-Coauthor.txt")

OUT_AUTHOR_GRAPH = os.path.join(EMB_GRAPH_DIR, "author_graph_emb_filtered.npy")
OUT_PAPER_GRAPH  = os.path.join(EMB_GRAPH_DIR, "paper_graph_emb.npy")


# ========== Node2Vec 超参数（已经调小） ==========

EMB_DIM = 128
WALK_LENGTH = 20            # 单条游走长度
NUM_WALKS_PER_AUTHOR = 5    # 每个作者起点生成的游走条数
WINDOW_SIZE = 10
WORKERS = 2                 # 线程少一点，稳一点
EPOCHS = 3                  # epoch 也先调低一些


# ========== 构图（过滤后） ==========

def build_hetero_graph(author_ids_set, paper_ids_set):
    """
    构建一个包含作者 & 论文的无向图，只用当前 ID 列表里的节点：

        节点：
            作者: author_id 本身 (例如 "1034146", "#1355779")
            论文: "P_{paper_id}" (例如 "P_381617")

        边：
            作者–作者: 来自 AMiner-Coauthor.txt，且两端作者都在 author_ids_set
            作者–论文: 来自 AMiner-Author2Paper.txt，且 author / paper 都在对应 ID 集
    """
    print("加载 Author2Paper / Coauthor，构建【过滤后的】图 ...")

    a2p, p2a = load_author2paper(A2P_TXT)
    co_edges = load_coauthor(COAUTHOR_TXT)

    G = nx.Graph()

    # 1) 作者–作者边
    cnt_co = 0
    for a, b, w in co_edges:
        a = str(a)
        b = str(b)
        if (a in author_ids_set) and (b in author_ids_set):
            G.add_edge(a, b, weight=w)
            cnt_co += 1

    print("  共著边数(过滤后):", cnt_co)

    # 2) 作者–论文边
    cnt_a2p = 0
    for author_id, paper_list in a2p.items():
        author_id = str(author_id)
        if author_id not in author_ids_set:
            continue
        for pid in paper_list:
            pid = str(pid)
            if pid not in paper_ids_set:
                continue
            paper_node = f"P_{pid}"
            G.add_edge(author_id, paper_node, weight=1.0)
            cnt_a2p += 1

    print("  作者-论文边数(过滤后):", cnt_a2p)
    print("  总节点数(过滤后):", G.number_of_nodes())
    print("  总边数(过滤后):", G.number_of_edges())

    return G


# ========== 流式随机游走 Corpus（只从作者节点起步） ==========

class RandomWalkCorpus:
    """
    一个可迭代对象，不一次性把所有游走塞进 list，
    而是每次 __iter__ 时动态生成游走，喂给 gensim.Word2Vec。
    """

    def __init__(self, G, author_nodes, walk_length, num_walks_per_author):
        self.G = G
        self.author_nodes = list(author_nodes)
        self.walk_length = walk_length
        self.num_walks_per_author = num_walks_per_author

    def __iter__(self):
        G = self.G
        nodes = self.author_nodes
        L = self.walk_length

        for _ in range(self.num_walks_per_author):
            random.shuffle(nodes)
            for start in nodes:
                if start not in G:
                    continue
                walk = [start]
                current = start
                for _ in range(L - 1):
                    neighbors = list(G.neighbors(current))
                    if not neighbors:
                        break
                    current = random.choice(neighbors)
                    walk.append(current)
                yield walk


# ========== 训练 Word2Vec 得到节点嵌入 ==========

def train_node2vec_embeddings(corpus, total_examples, dim=EMB_DIM,
                              window=WINDOW_SIZE, workers=WORKERS, epochs=EPOCHS):
    """
    用 Word2Vec 在随机游走序列上训练节点向量

    total_examples: 大致的 "句子条数"，用于 gensim 的进度估计。
    """
    print("训练 Word2Vec 作为 Node2Vec 嵌入 ...")
    model = Word2Vec(
        sentences=corpus,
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

def export_embeddings(model, author_ids, paper_ids):
    """
    按 author_ids_filtered.npy / paper_ids.npy 的顺序导出嵌入矩阵
    """
    os.makedirs(EMB_GRAPH_DIR, exist_ok=True)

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

    # 0) 载入当前的 ID 列表
    author_ids = np.load(AUTHOR_IDS_NPY, allow_pickle=True)
    paper_ids  = np.load(PAPER_IDS_NPY, allow_pickle=True)

    author_ids_set = {str(a) for a in author_ids}
    paper_ids_set  = {str(p) for p in paper_ids}

    print("作者 ID 数 =", len(author_ids_set))
    print("论文 ID 数 =", len(paper_ids_set))

    # 1) 构图（只保留当前 ID 列表相关的部分）
    G = build_hetero_graph(author_ids_set, paper_ids_set)

    # 2) 构造随机游走 corpus（只从作者节点起步）
    print("\n构造随机游走语料（流式） ...")
    author_nodes_in_graph = [a for a in author_ids_set if a in G]
    print("  参与游走的作者节点数 =", len(author_nodes_in_graph))

    corpus = RandomWalkCorpus(
        G,
        author_nodes=author_nodes_in_graph,
        walk_length=WALK_LENGTH,
        num_walks_per_author=NUM_WALKS_PER_AUTHOR,
    )

    total_walks = len(author_nodes_in_graph) * NUM_WALKS_PER_AUTHOR
    print("  预计随机游走条数 ≈", total_walks)

    # 3) 训练 Node2Vec (Word2Vec)
    print("\n开始训练节点嵌入 ...")
    model = train_node2vec_embeddings(
        corpus,
        total_examples=total_walks,
        dim=EMB_DIM,
        window=WINDOW_SIZE,
        workers=WORKERS,
        epochs=EPOCHS,
    )

    # 4) 导出嵌入矩阵
    print("\n导出作者 & 论文嵌入 ...")
    export_embeddings(model, author_ids, paper_ids)

    print("\n图嵌入生成完成。")


if __name__ == "__main__":
    main()
