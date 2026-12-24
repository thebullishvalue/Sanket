"""Refuse a nightly commit that would make the repository's history grow faster than the data.

    git add data/ranks && python3 scripts/check_bundle_growth.py

Run by .github/workflows/ranks.yml between `git add` and `git commit`. It reads what is staged under data/ranks and
fails (exit 1, nothing committed) when:

* a stored session, names, dropped-month, aliases or live-record file is changed (the store and the live record
  are append-only: ranks_store, forward);
* any other file there that is changed is larger than MAX_CHANGED (the small state and record files are rewritten
  as months complete; a large rewritten file is how the old bundle cost ~4 GB a year);
* everything the commit adds or changes comes to more than MAX_NIGHT (a normal night is one or two sessions,
  ~50 KB each; a catch-up after a long gap is allowed by GAP_ALLOW a session).
Deleting files (a month leaving the window) is always allowed: it adds nothing to history.
"""
import subprocess, sys

MAX_CHANGED = 512 * 1024
MAX_NIGHT = 3 * 1024 * 1024
GAP_ALLOW = 200 * 1024
IMMUTABLE = ("data/ranks/sessions/", "data/ranks/names/", "data/ranks/dropped/", "data/ranks/aliases/",
             "data/ranks/live/")


def git(*a) -> str:
    return subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout


def main() -> int:
    rows = [l.split("\t") for l in git("diff", "--cached", "--name-status", "--no-renames", "--", "data/ranks").splitlines() if l]
    added = changed = 0
    sessions = 0
    bad = []
    for st, path in ((r[0], r[-1]) for r in rows):
        if st == "D":
            continue
        size = int(git("cat-file", "-s", f":{path}").strip())
        if st == "M":
            changed += size
            if path.startswith(IMMUTABLE):
                bad.append(f"{path}: a stored file was rewritten (the store is append-only)")
            elif size > MAX_CHANGED:
                bad.append(f"{path}: rewritten at {size / 1e6:.1f} MB (over {MAX_CHANGED // 1024} KB)")
        else:
            added += size
            sessions += path.startswith("data/ranks/sessions/")
    limit = max(MAX_NIGHT, sessions * GAP_ALLOW)
    if added + changed > limit:
        bad.append(f"this commit adds {(added + changed) / 1e6:.1f} MB to history (limit {limit / 1e6:.1f} MB)")
    print(f"bundle commit: {sum(1 for r in rows if r[0] == 'A')} added ({added / 1e3:.0f} KB, {sessions} session(s)), "
          f"{sum(1 for r in rows if r[0] == 'M')} changed ({changed / 1e3:.0f} KB), {sum(1 for r in rows if r[0] == 'D')} deleted")
    for b in bad:
        print(f"REFUSED: {b}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
