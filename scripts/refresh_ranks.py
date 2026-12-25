"""Nightly: store every session NSE has published since the ranked book's data, keep the window, carry the books.

    python3 scripts/refresh_ranks.py

Run by .github/workflows/ranks.yml after NSE's evening files are out; safe to run any time (a session the store has
is not fetched again, a holiday has no file). The data is an append-only store (ranks_store): a night adds one file per
new session and never rewrites one, so the repository's history grows by the data itself (~50 KB a session), and
scripts/check_bundle_growth.py refuses a commit that breaks that. The live record of P ▲ and L ▼ (forward.py) is
logged the same way, one file per session.
"""
import os, sys
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import forward as FW         # noqa: E402
import nse_eq                # noqa: E402
import ranks as RK           # noqa: E402

days = RK.store.stored(RK.DATA)
last = days[-1]
today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
new = nse_eq.sessions_after(last.date(), today.date())
print(f"store to {last:%d %b %Y}; NSE sessions since: {new['date'].nunique() if len(new) else 0}")
RK.store.append(new, RK.DATA)
unanswered = new.attrs.get("unanswered")
# a split stock found tonight is recorded as one stock before any of its old rows can leave the window
panel, base, _ = RK.load_bundle()
_, _, alias = RK.join_splits(panel, base)
RK.store.record_aliases(alias, RK.DATA, RK.store.stored(RK.DATA)[-1])
RK.store.roll(RK.DATA)
days = RK.store.stored(RK.DATA)
print(f"store now {days[0]:%d %b %Y} – {days[-1]:%d %b %Y} · {len(days)} sessions")

# the 20-name book: carry its state to the last complete month and add those months to its record, so the live
# roll stays short however far the bundle slides
L = RK.live(fetch=False)
B = L["book"]
if B is not None and B.get("state") is not None:
    rec = pd.read_parquet(RK.DATA / "book20_record.parquet")
    add = B["record"][B["record"]["sig"] > rec["sig"].max()] if "period" in B["record"] else B["record"].iloc[0:0]
    add = add[add["period"] == "live"] if len(add) else add
    B["state"].to_parquet(RK.DATA / "book20_state.parquet", index=False)
    if len(add):
        pd.concat([rec, add], ignore_index=True).to_parquet(RK.DATA / "book20_record.parquet", index=False)
    print(f"20-name book: state after {B['state']['last_sig'].iloc[0]:%b %Y} · {len(add)} month(s) added to its record")

# the R3 shadow (studies/v29_rank_trend): the trend tape at each new month-end, and the month(s) each ranking's books
# completed, recorded beside the book the app offers; nothing in that book changes
sh = RK.update_shadow(L["engine"], L["panel"], alias=L["alias"])
if len(sh):
    last = sh.groupby(["book", "ranking"])["sig"].max()
    print("R3 shadow record: " + " · ".join(f"{b} {r} to {s:%b %Y}" for (b, r), s in last.items()))
else:
    print(f"R3 shadow: nothing complete yet (its first month-end is {RK.SHADOW_FROM:%d %b %Y})")

# the live record (studies/v31_forward): every P ▲ and L ▼ on the top 500 since 22 Dec 2026, at the screen's depth, and
# each one's outcome once its window ends; read by the reviews the protocol fixed in advance, nothing else
FW.log_signals(L["engine"], L["panel"])
FW.log_outcomes(L["engine"], alias=L["alias"])
lr = FW.live_record()
print(f"live record: {lr['sessions']} session(s) logged, {lr['events']} event(s) since {FW.LIVE_FROM:%d %b %Y}")
if unanswered:
    # what came before it is stored and will be committed; the run still ends as failed, so GitHub reports it, and the
    # next one asks for the day again before anything after it
    print(f"INCOMPLETE: NSE did not answer for {unanswered}; nothing after it was stored")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"unanswered={unanswered}\n")
