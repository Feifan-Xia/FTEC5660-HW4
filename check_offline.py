"""Offline checks for Task 1.1 and Task 1.2. No API key or network needed."""

import json
from pathlib import Path

import hw4


def main() -> None:
    folder = Path("public_test")
    tables = json.loads((folder / "tables.json").read_text(encoding="utf-8"))
    scores = [hw4.table_score(hw4.table_to_text(t["html"]), t) for t in tables]
    print(f"Task 1.1: {sum(scores) / len(scores):.1%} mean table score")
    for table, score in zip(tables, scores):
        print(f"  {score:6.1%} {table['source']} {table['caption']}")

    print("\nExample table text:")
    print(hw4.table_to_text(tables[0]["html"])[:900])

    corpus = hw4.load_corpus(folder / "corpus")
    meta = json.loads((folder / "docs.json").read_text(encoding="utf-8"))
    chunks_by_file = {name: hw4.chunk_document(name, html) for name, html in corpus.items()}
    problems = {
        name: hw4.document_problems(chunks, None, meta[name], name)
        for name, chunks in chunks_by_file.items()
    }
    passed = sum(not p for p in problems.values()) / len(problems)
    print(f"\nTask 1.2: {passed:.1%} of documents pass")
    for name, reasons in problems.items():
        if reasons:
            print(f"  {name}: {'; '.join(reasons)}")
    longest = max(len(c.page_content) for chunks in chunks_by_file.values() for c in chunks)
    print(f"Chunks: {sum(map(len, chunks_by_file.values()))}, longest: {longest} chars")


if __name__ == "__main__":
    main()
