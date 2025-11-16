# src/aminer/build_author_sim_from_fused_emb.py
"""
根据融合后的作者向量，为每个“评估作者”生成 Top-N 相似作者列表：
  - 读入: 
      data/intermediate/aminer/author_ids_filtered.npy
      data/embeddings/aminer/fused/author_fused_emb_v2.npy
      author_sim_eval_authors.npy
  - 输出:
      author_sim_indices.npy

注意：
  - 这里的 author_sim_indices.npy 每一行存的是“在 eval_author 列表中的索引 (0..N_eval-1)”
  - 评估脚本会把它解释成 index 模式，然后映射回作者 ID
"""

import os
import numpy as np

try:
    import faiss
except ImportError:
    faiss = None
    print("[warn] 未安装 faiss，将无法高效检索相似作者。请先安装: pip install faiss-cpu")


# ========== 路径 ==========

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))

INTER_DIR   = os.path.join(PROJECT_ROOT, "data", "intermediate", "aminer")
EMB_FUSED_DIR = os.path.join(PROJECT_ROOT, "data", "embeddings", "aminer", "fused")

AUTHOR_IDS_NPY       = os.path.join(INTER_DIR, "author_ids_filtered.npy")
AUTHOR_FUSED_EMB_NPY = os.path.join(EMB_FUSED_DIR, "author_fused_emb_v2.npy")

EVAL_AUTHORS_NPY = os.path.join(PROJECT_ROOT, "author_sim_eval_authors.npy")
OUT_SIM_IDX_NPY  = os.path.join(PROJECT_ROOT, "author_sim_indices.npy")

# ========== 配置 ==========

TOP_M = 200   # 每个作者保留多少个相似作者


def main():
    if faiss is None:
        print("[error] faiss 未安装，无法运行本脚本。")
        return

    print("PROJECT_ROOT        =", PROJECT_ROOT)
    print("AUTHOR_IDS_NPY      =", AUTHOR_IDS_NPY)
    print("AUTHOR_FUSED_EMB_NPY=", AUTHOR_FUSED_EMB_NPY)
    print("EVAL_AUTHORS_NPY    =", EVAL_AUTHORS_NPY)
    print("OUT_SIM_IDX_NPY     =", OUT_SIM_IDX_NPY)
    print("TOP_M               =", TOP_M)

    # 1) 全体作者 ID & 融合向量
    author_ids_all = np.load(AUTHOR_IDS_NPY, allow_pickle=True)
    author_ids_all = np.asarray(author_ids_all)  # shape (N_all,)
    author_id_to_idx = {str(a): i for i, a in enumerate(author_ids_all.tolist())}
    print("[info] 全体作者数 =", len(author_ids_all))

    fused_emb = np.load(AUTHOR_FUSED_EMB_NPY)
    if fused_emb.shape[0] != len(author_ids_all):
        raise ValueError(f"author_ids_filtered 数量 {len(author_ids_all)} "
                         f"与 融合向量行数 {fused_emb.shape[0]} 不一致")

    fused_emb = fused_emb.astype("float32")
    dim = fused_emb.shape[1]
    print("[info] 融合向量形状 =", fused_emb.shape)

    # 2) 评估作者列表（子集）
    eval_author_ids = np.load(EVAL_AUTHORS_NPY, allow_pickle=True)
    eval_author_ids = np.asarray(eval_author_ids)  # shape (N_eval,)
    print("[info] 评估作者数 =", len(eval_author_ids))

    # 3) 从全体嵌入中抽取“评估作者子集”的向量，并建立 {eval_idx -> 全局 idx}
    eval_to_global_idx = []
    eval_emb_list = []

    missing_in_global = 0
    for a in eval_author_ids:
        a_str = str(a)
        if a_str not in author_id_to_idx:
            # 理论上不会发生，如果发生了就跳过
            eval_to_global_idx.append(-1)
            eval_emb_list.append(np.zeros(dim, dtype="float32"))
            missing_in_global += 1
        else:
            gi = author_id_to_idx[a_str]
            eval_to_global_idx.append(gi)
            eval_emb_list.append(fused_emb[gi])

    eval_emb = np.vstack(eval_emb_list)   # (N_eval, dim)
    print("[info] eval_emb 形状 =", eval_emb.shape)
    print("[info] 在全体作者中找不到的 eval 作者数 =", missing_in_global)

    # 4) 在“评估作者子集”内部做相似度搜索（候选集合 = eval 作者集合）
    #    使用余弦相似度 -> 先 L2 归一化，然后用内积
    faiss.normalize_L2(eval_emb)
    index = faiss.IndexFlatIP(dim)
    index.add(eval_emb)  # size = N_eval

    print("[info] faiss Index 建立完成，索引作者数 =", index.ntotal)

    # 对每个 eval 作者查询 TOP_M+1（包含自己），然后去掉自己那一项
    k = min(TOP_M + 1, len(eval_author_ids))
    sims, idx = index.search(eval_emb, k)  # idx: (N_eval, k)

    # 去掉“自己”的结果（在子集中的索引 i）
    N_eval = len(eval_author_ids)
    sim_indices = np.zeros((N_eval, min(TOP_M, k - 1)), dtype=np.int32)

    for i in range(N_eval):
        row = idx[i].tolist()  # 里面是 0..N_eval-1
        # 去掉 i 本人
        row_wo_self = [j for j in row if j != i]
        # 取前 TOP_M 个
        row_wo_self = row_wo_self[:TOP_M]
        # 若不足 TOP_M，用 -1 填充（评估时可以忽略 -1）
        if len(row_wo_self) < TOP_M:
            row_wo_self += [-1] * (TOP_M - len(row_wo_self))
        sim_indices[i] = np.array(row_wo_self, dtype=np.int32)

    np.save(OUT_SIM_IDX_NPY, sim_indices)
    print("[done] 保存相似作者索引矩阵 ->", OUT_SIM_IDX_NPY, sim_indices.shape)
    print("       每行是 0..N_eval-1 的索引 (eval_author 内部索引)，-1 表示不存在填充。")


if __name__ == "__main__":
    main()
