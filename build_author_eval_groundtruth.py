# src/aminer/build_author_eval_groundtruth.py
"""
根据 AMiner-Coauthor.txt + author_ids_filtered.npy 重新构建：
  - author_sim_eval_authors.npy  : 参与评估的作者 ID 列表
  - author_pairs_strong.txt      : 强合作作者对 (仅限上述作者子图)

这些文件都会写到项目根目录，便于和评估脚本对接：
  ~/lqyxz/LLM/author_sim_eval_authors.npy
  ~/lqyxz/LLM/author_pairs_strong.txt
"""

import os
import numpy as np
from collections import defaultdict

from aminer_parsers import load_coauthor

# ========== 路径配置 ==========

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))

RAW_DIR   = os.path.join(PROJECT_ROOT, "data", "raw", "aminer")
INTER_DIR = os.path.join(PROJECT_ROOT, "data", "intermediate", "aminer")

AUTHOR_IDS_NPY = os.path.join(INTER_DIR, "author_ids_filtered.npy")
COAUTHOR_TXT   = os.path.join(RAW_DIR, "AMiner-Coauthor.txt")

OUT_EVAL_AUTHORS = os.path.join(PROJECT_ROOT, "author_sim_eval_authors.npy")
OUT_STRONG_PAIRS = os.path.join(PROJECT_ROOT, "author_pairs_strong.txt")

# ========== 超参数（你可以按需调整） ==========

MIN_STRONG_WEIGHT = 2     # 共著次数 >= 2 视为“强合作”
MIN_GT_PER_AUTHOR = 1     # 至少有 1 个强合作合作者才参与评估


def main():
    print("PROJECT_ROOT      =", PROJECT_ROOT)
    print("AUTHOR_IDS_NPY    =", AUTHOR_IDS_NPY)
    print("COAUTHOR_TXT      =", COAUTHOR_TXT)
    print("OUT_EVAL_AUTHORS  =", OUT_EVAL_AUTHORS)
    print("OUT_STRONG_PAIRS  =", OUT_STRONG_PAIRS)
    print("MIN_STRONG_WEIGHT =", MIN_STRONG_WEIGHT)
    print("MIN_GT_PER_AUTHOR =", MIN_GT_PER_AUTHOR)

    # 1) 读入当前作者 ID 列表（有 embedding 的作者全集）
    author_ids_all = np.load(AUTHOR_IDS_NPY, allow_pickle=True)
    author_ids_all = np.asarray(author_ids_all)
    author_set_all = set(str(a) for a in author_ids_all.tolist())
    print("[info] author_ids_filtered 总数 =", len(author_set_all))

    # 2) 读取共著关系
    co_edges = load_coauthor(COAUTHOR_TXT)
    print("[info] AMiner-Coauthor 边总数 =", len(co_edges))

    # 3) 构建“强合作邻接表”（双向）
    strong_neighbors = defaultdict(set)
    total_strong_edges = 0

    for a, b, w in co_edges:
        a = str(a)
        b = str(b)
        # 只考虑在 author_ids_filtered 内的作者
        if a not in author_set_all or b not in author_set_all:
            continue
        # 共著次数不足阈值的不算“强合作”
        if w < MIN_STRONG_WEIGHT:
            continue
        strong_neighbors[a].add(b)
        strong_neighbors[b].add(a)
        total_strong_edges += 1

    print("[info] 强合作边数 (无向边计数) =", total_strong_edges)
    num_authors_with_gt = sum(1 for a in strong_neighbors if len(strong_neighbors[a]) >= MIN_GT_PER_AUTHOR)
    print("[info] 至少有 1 个强合作合作者的作者数 =", num_authors_with_gt)

    # 4) 决定“参与评估”的作者集合
    eval_authors = [a for a in strong_neighbors.keys()
                    if len(strong_neighbors[a]) >= MIN_GT_PER_AUTHOR]
    eval_authors = sorted(eval_authors)   # 排个序，方便复现
    print("[info] 参与评估的作者数 =", len(eval_authors))

    # 5) 保存 eval 作者列表
    eval_author_ids_arr = np.array(eval_authors, dtype=object)
    np.save(OUT_EVAL_AUTHORS, eval_author_ids_arr)
    print("[done] 保存评估作者列表 ->", OUT_EVAL_AUTHORS, eval_author_ids_arr.shape)

    # 6) 保存强合作对（只写 eval 子图内的边）
    with open(OUT_STRONG_PAIRS, "w", encoding="utf-8") as fout:
        cnt_pairs = 0
        eval_set = set(eval_authors)
        for a in eval_authors:
            for b in strong_neighbors[a]:
                if b not in eval_set:
                    continue
                # 写成一对 (a, b)，不去重没关系，评估时会用 set 去重
                fout.write(f"{a} {b}\n")
                cnt_pairs += 1

    print("[done] 写入强合作对 ->", OUT_STRONG_PAIRS, "总行数 =", cnt_pairs)


if __name__ == "__main__":
    main()
