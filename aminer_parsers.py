# src/aminer/aminer_parsers.py
import json
from collections import defaultdict


def load_authors_json(path):
    """
    解析 Aminer-Author.json

    返回:
        authors: dict[author_id(str)] = {
            "name": str, "publish": int, "interests": str
        }
    """
    authors = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)
            aid = str(j["index"])
            authors[aid] = {
                "name": j.get("author", "").strip(),
                "publish": int(j.get("publish", "0")),
                "interests": j.get("interests", ""),
            }
    return authors


def load_papers_json(path):
    """
    解析 Aminer-paper(final).json 或 Aminer-Paper.json

    返回:
        papers: dict[paper_id(str)] = {
            "title": str,
            "authors": str,
            "year": str,
            "venue": str,
            "abstract": str,
            "references": [str, ...]
        }
    """
    papers = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)
            pid = str(j["index"])
            papers[pid] = {
                "title": j.get("title", ""),
                "authors": j.get("authors", ""),
                "year": j.get("year", ""),
                "venue": j.get("venue", ""),
                "abstract": j.get("abstract", ""),
                "references": [str(x) for x in j.get("references", [])],
            }
    return papers


def load_author2paper(path):
    """
    解析 AMiner-Author2Paper.txt

    每行: idx  paper_id  author_id  position
    返回:
        a2p[author_id(str)] = [paper_id(str), ...]
        p2a[paper_id(str)]  = [(author_id(str), position(int)), ...]
    """
    a2p = defaultdict(list)
    p2a = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            # idx = parts[0]
            paper_id = parts[1]
            author_id = parts[2]
            position = int(parts[3])
            a2p[author_id].append(paper_id)
            p2a[paper_id].append((author_id, position))
    return a2p, p2a


def load_coauthor(path):
    """
    解析 AMiner-Coauthor.txt

    每行: authorA  authorB  weight
    返回:
        edges: [(a(str), b(str), w(int)), ...]
    """
    edges = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            a = parts[0]   # 可能以 '#' 开头
            b = parts[1]
            w = int(parts[2])
            edges.append((a, b, w))
    return edges
