"""Diff two macros_v2.json files: which macros changed value, appeared or disappeared.

Usage: python analysis/compare_macros.py OLD.json NEW.json [--out diff.json]
"""
import argparse
import json


def diff_macros(old, new):
    changed = {k: {"old": old[k]["value"], "new": new[k]["value"], "desc": new[k].get("desc", "")}
               for k in old.keys() & new.keys() if old[k]["value"] != new[k]["value"]}
    return {"n_old": len(old), "n_new": len(new), "changed": dict(sorted(changed.items())),
            "added": sorted(new.keys() - old.keys()), "removed": sorted(old.keys() - new.keys())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out")
    a = ap.parse_args()
    d = diff_macros(json.load(open(a.old)), json.load(open(a.new)))
    print(f"{len(d['changed'])} changed, {len(d['added'])} added, {len(d['removed'])} removed")
    for k, v in d["changed"].items():
        print(f"  {k}: {v['old']} -> {v['new']}   ({v['desc']})")
    if a.out:
        json.dump(d, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
