"""CLI: python -m plephys.docs <command> ...

  inventory FOLDER [--skip REGEX]                 document table (id, revision, date, self-status, flags)
  currency  FOLDER [--skip REGEX] [--all]         governing revision per family, conflicts, ambiguities
  clauses   FILE [CITATION ...]                   clause labels of a file, or look citations up
  check     FOLDER REGISTER(.csv|.xlsx) [--sheet S] [--skip REGEX] [--cap N]   validate a register
  find      FOLDER "query words" [--value V] [--skip REGEX]                   governing-clause search
"""

from __future__ import annotations

import argparse
import sys
import warnings


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="python -m plephys.docs", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inventory"); a.add_argument("folder"); a.add_argument("--skip")
    a = sub.add_parser("currency"); a.add_argument("folder"); a.add_argument("--skip"); a.add_argument("--all", action="store_true")
    a = sub.add_parser("clauses"); a.add_argument("file"); a.add_argument("citations", nargs="*")
    a = sub.add_parser("check"); a.add_argument("folder"); a.add_argument("register"); a.add_argument("--sheet")
    a.add_argument("--skip"); a.add_argument("--cap", type=int)
    a = sub.add_parser("find"); a.add_argument("folder"); a.add_argument("query"); a.add_argument("--value")
    a.add_argument("--skip")
    ns = ap.parse_args(argv)
    from . import build_corpus, format_table, identify, index_document, inventory, read_register, validate_register
    from .register import find_requirement
    if ns.cmd == "inventory":
        print(format_table(inventory(ns.folder, ns.skip)))
    elif ns.cmd == "currency":
        print(build_corpus(ns.folder, ns.skip).report(only_families_with_issues=not ns.all))
    elif ns.cmd == "clauses":
        ix = index_document(identify(ns.file))
        if not ns.citations:
            for c in ix.clauses:
                print(f"{c.label:24s} {c.kind:12s} p{c.page}{' OCR' if c.ocr else ''}  {c.title[:80]}")
        for cit in ns.citations:
            lr = ix.lookup(cit)
            print(f"== {cit}: found={lr.found} via {lr.method} {lr.note}")
            for c in lr.clauses:
                print(c.text[:1500])
    elif ns.cmd == "check":
        corpus = build_corpus(ns.folder, ns.skip)
        print(validate_register(read_register(ns.register, ns.sheet), corpus, cap_rows=ns.cap).format())
    elif ns.cmd == "find":
        corpus = build_corpus(ns.folder, ns.skip)
        for h in find_requirement(corpus, ns.query, ns.value):
            ocr = " [OCR - verify against the image]" if h.provenance == "ocr" else ""
            print(f"{h.score:.2f} {h.document} | {h.clause}{ocr} | {h.snippet[:150]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
