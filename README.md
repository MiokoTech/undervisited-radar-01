# Undervisited Radar — make.fun entry

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/MiokoTech/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/MiokoTech/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout**
($500 pot): given one snapshot of Roblox games, rank the under-25,000-visit
games most likely to pass 100,000 visits within the next 30 days.

Sign up for make.fun through my referral link:
https://make.fun/r/7v6ngb2n

## What it does

`main.py` (Python 3.13, standard library only) reads one snapshot JSON from
`/input/<id>.in` and writes `{"ranked": [...]}` — at most 10 eligible game
ids, likeliest first — to `/output/<id>.out`. One run per snapshot, about
0.12 s worst case, fully deterministic: the same input always writes the
same bytes (verified: two runs over all 13 public examples byte-identical).

## Approach

A breakout is a question about the *multiplier*, not about today's size:
a game breaks out when its visits plus its next 30 days reach 100,000,
so what matters is how many times its current daily visits the next 30
days will average. The program predicts `log(multiplier)` and turns it
into a breakout probability:

```
P(breakout) = 1 - Phi((log(needed multiplier) - predicted log multiplier) / sigma)
```

The predictor is a gradient-boosted ensemble — 300 depth-3 regression
trees, learning rate 0.05, every distinct feature value tried as a split
— fitted offline on the kit's 12 public practice snapshots, whose 30-day
outcomes are known (`fit.py`, numpy at fit time only; the shipped program
just walks the trees). The fitted trees ship as plain JSON data in
`weights.json` (38 features, 3476 nodes, sigma 0.469). Games with
P >= 0.20 are listed, likeliest first, at most 10.

The threshold, the sigma widening (1.3x), and the gate numbers were not
picked on the scores the model gets on weeks it was fitted on. They were
picked by leave-one-case-out validation: a fresh model per held-out week,
same candidates, best held-out total wins. Picking on in-sample scores
would reward constants that only look good because the trees memorised
those weeks — the no-breakout gate most of all, since its whole job is
the week nobody has seen yet.

## Signals

The practice data punished the obvious ideas, so the model leans on
different ones:

* **Sustained growth, not spikes.** A single big day fades within days;
  what persists is growth spread over the whole 14 days, especially the
  log-linear slope over the *nonzero* days (`slope_nz`). New launches
  have leading zeros, so a naive slope over all 14 days fakes an enormous
  growth rate for every fresh launch — the nonzero-day slope fixes that.
* **Staying power.** A game's share of visits that became favorites and
  its average session length are noisy but real signals of whether a
  launch keeps compounding or dies after its first days. The model uses
  them mostly as *interactions* with growth (`fav x slope`,
  `sess x slope`): fast growth only counts when players actually stay.
* **Level and headroom.** Recent daily volume (`log_last3`, `log_last7`)
  sets the base the multiplier acts on, and `log_headroom` measures how
  far the game still has to go to 100,000.
* **Shape.** Last-day vs last-3-days level, 3-day slope, log-volatility
  of the daily series, spike ratio (max day / median day), share of
  increasing days, and days since the first nonzero day — these separate
  steady growers from one-day spikes and fading launches.

What does *not* carry signal, and is ignored: names, creators, ids and
snapshot dates are drawn at random in the simulation.

## The no-breakout gate

Some weeks nothing breaks out, and on those weeks any pick scores 0 while
an empty list scores 1. The program answers with an empty list when all
three hold: the platform is drifting down (established 25k+ games' last-7
days / first-7-days visits < 0.98), the field looks weak (sum of breakout
probabilities < 2.4), and no single game is convincing (best P < 0.6).
On the three public no-breakout weeks this fires correctly; on the one
public normal week whose platform also drifted down (p06, drift 0.923)
it stays off because that week's field is much stronger (sum of P 3.10
at the fitted sigma widening).

The gate's numbers earned their keep in the leave-one-case-out check:
with a coarser split search the held-out no-breakout weeks stopped
firing the gate at all, which is what pushed the fit to try every
distinct split value. The shipped gate fires on all three held-out
no-breakout weeks too.

## Practice results

Scores from the kit's own checker (`node
examples/reference/checker/pack/main.ts`) on the 13 public examples,
using the shipped model. The bar is 1.0 for ex1 and 0.4 for p01–p12.

| case | week kind | breakouts | picks | score | bar |
|------|-----------|-----------|-------|-------|-----|
| ex1  | brief example | 1 | 1 | 1.00 | pass |
| p01  | quiet   | 2 | 2 | 0.61 | pass |
| p02  | quiet   | 2 | 3 | 0.77 | pass |
| p03  | quiet   | 3 | 4 | 0.64 | pass |
| p04  | normal  | 5 | 4 | 0.65 | pass |
| p05  | normal  | 4 | 3 | 0.83 | pass |
| p06  | normal  | 7 | 5 | 0.64 | pass |
| p07  | viral   | 15 | 10 | 0.89 | pass |
| p08  | viral   | 14 | 10 | 0.93 | pass |
| p09  | viral   | 16 | 10 | 0.91 | pass |
| p10  | no-breakout | 0 | 0 | 1.00 | pass |
| p11  | no-breakout | 0 | 0 | 1.00 | pass |
| p12  | no-breakout | 0 | 0 | 1.00 | pass |

Total 10.8775 / 13, 13 of 13 pass their bar (9.8775 / 12 on the practice
snapshots alone). The higher threshold (0.20 instead of the 0.15 a
first cut suggested) is why the quiet weeks pick only 2–4 games instead
of more: with so few breakouts, extra picks cost more than they earn, and
the held-out check agreed — the 0.20 threshold was the best of the
candidates out-of-sample, not in-sample.

Honest generalization estimate: leave-one-case-out validation (a fresh
model per held-out week, same threshold and gate) gives 9.3640 / 12
summed score with 12 of 12 passing at 0.4 — the shipped model was fit
on all 12 practice weeks, so its table above is in-sample and a little
optimistic. Held-out per-week scores at the shipped constants: p01 0.61,
p02 1.00, p03 0.77, p04 0.42, p05 0.83, p06 0.42, p07 0.69, p08 0.85,
p09 0.78, p10–p12 1.00. The weakest held-out weeks are the normal ones
(p04, p06, both 0.42), where the field is crowded and the ranking
between near-equal candidates is mostly noise. A few games in every
snapshot are also flat at the snapshot and only start rising inside
the 30 days, which nothing in the data can show.

## How to run it

```sh
python3 main.py /path/to/<id>.in        # writes <id>.out to $MAKEFUN_OUTPUT_DIR, /output, or ./output
```

Or the way the grader runs it: one snapshot mounted at `/input/<id>.in`,
fresh `/output`, `python3 main.py` with no arguments. `weights.json` must
sit next to `main.py`; if it cannot be read, the program falls back to a
plain heuristic ranking instead of crashing.

Reproduce the fit:

```sh
python3 fit.py <kit-dir> .   # rewrites weights.json (needs numpy, fit time only)
python3 loco.py              # leave-one-case-out check of the pipeline
```

## Layout

* `main.py` — the whole entry: features, model walk, ranking, gate, I/O.
* `weights.json` — fitted ensemble (300 trees) and decision constants.
* `fit.py` — the fitting script that produced `weights.json`.
* `loco.py` — leave-one-case-out validation of the pipeline.
* `.makefun/owner.json` — owner wallet for the entry.
* `LICENSE` — MIT.
