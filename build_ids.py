# src/aminer/build_ids.py
import os
import numpy as np
from aminer_parsers import load_authors_json, load_papers_json, load_author2paper, load_coauthor

# === 自动推断项目根目录 ===
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))

RAW_DIR   = os.path.join(PROJECT_ROOT, "data", "raw", "aminer")
INTER_DIR = os.path.join(PROJECT_ROOT, "data", "intermediate", "aminer")

AUTHOR_JSON  = os.path.join(RAW_DIR, "Aminer-Author.json")
PAPER_JSON   = os.path.join(RAW_DIR, "Aminer(final)", "Aminer-paper(final).json")
A2P_TXT      = os.path.join(RAW_DIR, "AMiner-Author2Paper.txt")
COAUTHOR_TXT = os.path.join(RAW_DIR, "AMiner-Coauthor.txt")

OUT_AUTHOR_IDS = os.path.join(INTER_DIR, "author_ids_filtered.npy")
OUT_PAPER_IDS  = os.path.join(INTER_DIR, "paper_ids.npy")


def sort_author_ids(author_ids):
    """
    把作者 ID 排一下序，保证顺序可复现：
    - 先按去掉 '#' 后的整数大小排序
    - 同一个数字，带 '#' 的排在后面（可按需要调整）
    """
    def key_fn(aid):
        aid = str(aid)
        has_hash = aid.startswith("#")
        num_str = aid.lstrip("#")
        try:
            num = int(num_str)
        except ValueError:
            num = 10**12
        return (num, has_hash)

    return sorted(author_ids, key=key_fn)


def sort_paper_ids(paper_ids):
    """
    论文 ID 基本都是整数字符串，直接按整数排序。
    """
    def key_fn(pid):
        try:
            return int(str(pid))
        except ValueError:
            return 10**12
    return sorted(paper_ids, key=key_fn)


def main():
    print("PROJECT_ROOT =", PROJECT_ROOT)
    print("RAW_DIR      =", RAW_DIR)
    os.makedirs(INTER_DIR, exist_ok=True)

    # 1) 从 JSON 读取作者 / 论文全集（带语义信息）
    print("\n[1] 读取 Aminer-Author.json / Aminer-paper(final).json ...")
    authors_json = load_authors_json(AUTHOR_JSON)
    papers_json  = load_papers_json(PAPER_JSON)
    author_ids_from_json = set(authors_json.keys())
    paper_ids_from_json  = set(papers_json.keys())
    print("  authors_json  :", len(author_ids_from_json))
    print("  papers_json   :", len(paper_ids_from_json))

    # 2) 从 Author2Paper 读取作者 / 论文（用于评价 / 图结构）
    print("\n[2] 读取 AMiner-Author2Paper.txt ...")
    a2p, p2a = load_author2paper(A2P_TXT)
    author_ids_from_a2p = set(a2p.keys())
    paper_ids_from_a2p  = set(p2a.keys())
    print("  authors_from_a2p :", len(author_ids_from_a2p))
    print("  papers_from_a2p  :", len(paper_ids_from_a2p))

    # 3) 从 Coauthor 读取作者（共著图）
    print("\n[3] 读取 AMiner-Coauthor.txt ...")
    edges = load_coauthor(COAUTHOR_TXT)
    author_ids_from_co = set()
    for a, b, _ in edges:
        author_ids_from_co.add(str(a))
        author_ids_from_co.add(str(b))
    print("  authors_from_coauthor:", len(author_ids_from_co))

    # 4) 统一作者 ID 集合
    #    - 为了图结构完整性：并上 coauthor 里的作者
    #    - 为了语义：并上 json 作者
    #    - 为了评估：并上 a2p 里的作者
    print("\n[4] 统一作者 & 论文 ID 集合 ...")
    all_author_ids = author_ids_from_json | author_ids_from_a2p | author_ids_from_co
    # 如果你只想保留至少发过一篇论文的作者，可以改成：
    # all_author_ids = author_ids_from_a2p | author_ids_from_co
    # 或再与 author_ids_from_json 取交集

    # 论文 ID：主要使用 Author2Paper 中出现且在 final json 中有语义的论文
    all_paper_ids = paper_ids_from_a2p & paper_ids_from_json

    print("  unified authors:", len(all_author_ids))
    print("  unified papers :", len(all_paper_ids))

    # 5) 排序并保存为 npy
    print("\n[5] 排序并保存 npy ...")
    author_ids_sorted = sort_author_ids(all_author_ids)
    paper_ids_sorted  = sort_paper_ids(all_paper_ids)

    author_ids_arr = np.array(author_ids_sorted, dtype=object)
    paper_ids_arr  = np.array(paper_ids_sorted, dtype=object)

    np.save(OUT_AUTHOR_IDS, author_ids_arr)
    np.save(OUT_PAPER_IDS, paper_ids_arr)

    print("  author_ids_filtered.npy ->", OUT_AUTHOR_IDS, author_ids_arr.shape)
    print("  paper_ids.npy          ->", OUT_PAPER_IDS, paper_ids_arr.shape)


if __name__ == "__main__":
    main()
