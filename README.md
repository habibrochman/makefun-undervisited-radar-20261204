# makefun-undervisited-radar-20261204

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/habibrochman/makefun-undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/habibrochman/makefun-undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty ($500 in USDC). It ranks the Roblox games under 25,000 visits most likely to pass 100,000 visits within the 30 days after the snapshot.

## Method

A logistic model over 30 per-game features, fitted offline on the 12 public practice snapshots (2,325 eligible games, 68 breakouts) and validated leave-one-snapshot-out. The strongest signals are a trimmed log-linear projection of future visits (the two largest daily counts are dropped first, so a one- or two-day spike cannot fake growth), the smoothness of the exponential trend, the favorites share, and the level. A snapshot-level gate outputs an empty list for a week that looks like a no-breakout week (established games drifting down, platform flat, almost no game growing), and the list length adapts to the expected number of breakouts.

Practice results with the official checker (bar 0.4): **10/12 snapshots pass** (mean score 0.662); honest leave-one-snapshot-out: 9/12, mean 0.634. It beats every naive baseline (top-10 by visits, top-10 by last-day visits, naive log-slope ranker) in every week type, and scores a perfect 1.0 on all three no-breakout practice weeks via the empty-list gate.

## Run it

```sh
python3 main.py <snapshot.in> <answer.out>
```

Without arguments it reads the single `*.in` file under `/input` and writes `/output/<id>.out`, as the grader runs it. Python 3.13 standard library only, deterministic (no randomness, ties broken by game id), ~0.07 s per snapshot.

---

<sub>Entered on [make.fun](https://make.fun/?ref=makefun-ruby-velvet-costume&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
