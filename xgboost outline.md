# XGBoost Outline

**Goal:** predict podium finishers from any given starting grid.

For each driver $D_1 \dots D_{22}$, predict the probability of finishing on the podium.

## Existing features

- **LogGrid**: $\log(\text{Grid Position})$
- **DriverForm**: average finish over the last 5 races (ao5)
- **TeamForm**: average team finish over the last 5 races
- **ConstructorPoints**
- **DriverShare**: driver's share of team points
- **Reliability**: % of races DNFed
- **GapToFastest**: % gap to pole
- **GapToTeammate**: % gap to teammate
- **GridPaceInteraction**: $\text{centred}(\text{LogGrid}) \times \text{centred}(\text{DriverForm})$

## To add

### Track performance score $f(S, \Delta)$

For any given track: the driver's previous results there, scored by start position and places gained or lost.

#### Definitions

$$S = \log(\text{Start}), \qquad \Delta = \log(\text{Start}) - \log(\text{Finish})$$

$$u = \frac{\log(\text{Start})}{\log N} \in [0, 1] \qquad (0 = \text{pole},\ 1 = \text{last})$$

$N$ = number of cars in that race (20 in 2022–2025, 22 in 2026).

#### Function

$$
f(S, \Delta) =
\begin{cases}
\Delta - \gamma u & \Delta \ge 0 \quad \text{(gained places)} \\[4pt]
\lambda \, \Delta \, \big(1 + \beta (1 - u)\big) - \gamma u & \Delta < 0 \quad \text{(lost places)}
\end{cases}
$$

Starting values: $\lambda = 2$, $\beta = 1$, $\gamma = 0.3$

#### Target behaviour

Gained places ($\Delta > 0$):

- S low, $\Delta$ high → **Very good**
- S high, $\Delta$ high → **Good**
- S low, $\Delta$ low → **Ok**
- S high, $\Delta$ low → **Bad**

Lost places ($\Delta < 0$):

- S low, $|\Delta|$ low → **Ok**
- S high, $|\Delta|$ low → **Ok** (formula gives Bad, see note)
- S high, $|\Delta|$ high → **Bad**
- S low, $|\Delta|$ high → **Very bad**

> **Note:** "S high, small gain = Bad" and "S high, small loss = Ok" can't both hold without gaining a place scoring worse than losing one. The formula gives Bad for both. Set $\gamma = 0$ to make both Ok instead.

> **Check:** P1 → P2 scores $f = -2.77$, close to Very bad. Test $\beta$ on 2025 so front-runners aren't over-punished.

#### Data rules

- **Feature for a race**: mean of $f$ over the driver's last 3 finished races **at this track** (ao3, else the average of 2 or 1), from earlier races only (`shift(1)`).
- **DNF**: a non-result. $f$ = NaN, skipped by the ao3 (roll over finishes only, then `reindex → ffill → shift(1)`).
- **No history**: neutral, fill with $0$.
- **Pit-lane start**: Start = (number of grid starters) + rank among pit-lane starters, tie-broken by qualifying position.
- **Tuning**: choose $\lambda, \beta, \gamma$ on 2025 at most, never on 2026.

### Practice pace

Each driver's best lap in each practice slot, as a % gap to the fastest lap of that session.

#### Session slots

- **Normal weekend**: FP1, FP2, FP3
- **Sprint weekend**:
  - FP1 → FP1
  - FP2 → FP2 (2022) / Sprint Shootout, `SS` (2023) / Sprint Qualifying, `SQ` (2024 onwards)
  - FP3 → Sprint (fastest lap from `laps`)

#### Missing times

- **Rookie drives the car**: the race driver takes their race teammate's time. The roster is the qualifying entry list: anyone in FP who isn't in qualifying is a stand-in.
- **Both team drivers missing**: use the time of the driver placed $\lfloor \text{TeamForm} \rfloor$ in that same session. If that position doesn't exist, use the session's slowest time.
- **Session missing entirely**: skip it.

> **Decide:** one column per slot (FP1Gap, FP2Gap, FP3Gap), where a skipped session is NaN and XGBoost handles it natively, or one combined column (the average gap over the sessions that exist).

### IsSprintWeekend

- **IsSprintWeekend**: boolean, 1 if the weekend has a sprint, else 0.
- Lets the model trust the FP2 and FP3 slots differently on sprint weekends, where they hold full-effort SQ and Sprint laps instead of practice laps.
- Known from the calendar in advance, so no leakage.

### Pre-season testing

- Used for round 1, where TeamForm has no earlier races.
- Load with `fastf1.get_testing_session(year, test_number, day)`.

> **Decide:** map testing rank onto the TeamForm scale (rank → average finish of that rank in the training years), or add a separate `TestingGap` feature (% to the fastest team) and let the model learn how much to trust it.

## Learning resources

In order. Steps 1–4 are enough to build and explain the model (about 2–3 hours).

1. **StatQuest, "Decision and Classification Trees, Clearly Explained"** (YouTube): what a single tree does, and why scaling and `log(Grid)` stop mattering.
2. **StatQuest, "Gradient Boost" Parts 3–4** (YouTube): boosting for classification. Each tree fits `y - p`, the output is a sum in log-odds, then the sigmoid.
3. **StatQuest, "XGBoost" Parts 1–4** (YouTube): what XGBoost adds. Regularisation (λ), the gain formula, and in Part 4 how it handles NaN (missing practice times).
4. **XGBoost docs, [Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)**: the official maths, matching StatQuest Part 3.
5. **XGBoost docs, "Notes on Parameter Tuning"**: which settings fight overfitting (`max_depth`, `learning_rate`, `n_estimators`, early stopping).
6. **SHAP docs, "An introduction to explainable AI with Shapley values"**: explaining one prediction ("why is VER at 85%?").
7. **scikit-learn user guide, "Probability calibration"**: checking that 30% really means 30%, which matters for betting EV.

> **Checkpoint:** fit 3 trees with `max_depth=1`, add up their leaf values for one driver by hand, apply the sigmoid, and match `predict_proba` with `np.allclose`.
