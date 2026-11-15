# 02 — Review of the proposal and agreed revisions

Outcome of a detailed review on 2026-10-19. The core idea holds: we found no prior work that
diagnoses **individual** failures of locomotion policies with causal interventions. Nearby
work estimates hidden properties (RMA/A-RMA; Hybrid Internal Model treats friction/terrain as
disturbances estimated from the robot's response; Margolis et al. reward friction estimation,
which makes the robot scuff its foot) but none asks *why each fall happened*.

The revisions below are **adopted** unless marked otherwise. Each says what changes in the
proposal text.

---

## R1 — The "correct estimate" is not correct in the hole or beyond range  *(adopted; most important)*

**Problem.** Calling a fall a misjudgment is a counterfactual: *had the policy held the right
estimate of μ_true, with everything else unchanged, it would not have fallen.* The original
protocol instead patches the estimate from a successful episode at the **nearest well-trained
value μ_near** — i.e., the network's state for a *different* friction. That answers "would
acting as if friction were μ_near have saved it?"

**Worked example.** Train μ ∈ [0.2, 1.2] with a hole at [0.45, 0.55]; robot falls at μ = 0.5;
neighbours 0.4 and 0.6.
- *True misjudgment:* probe reads 0.9 → aggressive strides → fall. Patch 0.4's estimate →
  careful gait → survives. Correctly labeled misjudgment.
- *True misresponse:* probe reads 0.5 (sensing interpolates fine — it saw 0.4 and 0.6), but
  the acting part never learned the 0.5 response. Patch 0.4's estimate → acting part gets an
  input it knows → survives → **wrongly** labeled misjudgment. The patch changed the estimate
  *and* routed around the broken response.
- **Directional bias:** low-friction gaits are conservative (short strides, careful
  placement) and usually work on grippier ground too, so the lower-neighbour patch may save
  many falls regardless of cause → pushes the count toward misjudgment. (Opposite direction to
  R2's bias; they won't cancel cleanly, and they differ by region.)
- **Beyond range** (μ = 0.1, min trained 0.2): no learned correct estimate exists; patching the
  0.2 estimate is **clamping**. Survival means "clamping helps", not "the estimate was wrong
  and the right one fixes it."

**Revision.** Main diagnosis is **Variant A — probe-set patch**. With probe μ̂ = w·h + b at the
decisive layer:

    h' = h + ((μ_true − μ̂(h)) / ‖w‖²) · w

- Probe reads exactly μ_true after the patch (interpolation in the hole, extrapolation beyond).
- No donor episode needed: posture, phase, everything ⟂ w comes from the fall itself — the
  gait-phase matching problem disappears for diagnosis.
- Apply at **every step** after the saved state (see R2).

**Variant B — donor patch** from the nearest well-trained value, run for **both neighbours**
(lower and upper). Kept as a secondary measurement.

Reading the pattern (see CLAUDE.md §5 for the full table):
- A saves → **misjudgment**
- A fails, B saves → **misresponse, substitute exists** (acting part can't handle μ_true but
  can handle a nearby value it knows)
- A fails, B fails → **misresponse or unrecoverable** (separate with R2's teacher check)
- Beyond range, only clamp saves → **saved by clamping**

**Checks.**
- Record the pre-patch probe reading. If it already ≈ μ_true, A is nearly a no-op and *should*
  fail; if A saves those falls anyway, the probe direction is not the one the policy uses (R3).
- Compare lower vs. upper neighbour in B; if only the lower one ever saves, B is measuring gait
  conservativeness, not estimate correctness.
- **OOD check:** large moves along w (esp. beyond range) can leave the training activation
  manifold. Compute Mahalanobis distance of h' to training activations at that layer; flag
  patches outside the training spread.

**RMA alignment.** The teacher encoder takes μ as input, so z(μ_true) is computable even in the
hole and (by extrapolation) beyond range. The ẑ→z swap is therefore *Variant A done exactly*,
a proper ground truth for A. The donor patch would disagree with it in the hole by
construction.

**Proposal edits:** rewrite §3.4 steps 2–3; add label set; mention RMA alignment in the
"diagnosis check".

---

## R2 — Every failure of the method gets counted as misresponse  *(adopted)*

**Problem.** "Still falls" is labeled misresponse, but it can also mean: the probe direction
captures only part of the estimate (nonlinear / multi-dimensional); the patch was applied too
briefly; or the saved state was already past recovery. All inflate misresponse.

**Revision.**
- **Patch every step** from the save point to episode end. With history stacking the estimate is
  recomputed next step; the GRU hidden state carries the old estimate forward.
- **Unrecoverable label:** from the same saved state, run a privileged teacher (RMA stage-1
  policy given true params). If it also falls → "unrecoverable at Δ"; drop from the split and
  try an earlier Δ. *Caveat:* beyond range the teacher may fall because of its own response
  limits; treat it as a recoverability proxy and report it.
- **Misresponse requires whole-layer patch (from a matched donor) also to fail.**
- Sweep Δ (time before fall where replay starts) as already planned in the sensitivity analysis.

---

## R3 — Subspace patching can mislead  *(adopted)*

Makelov et al. (ICLR 2024) show that patching along a subspace can achieve the intended effect
by activating a **dormant parallel pathway** causally disconnected from the output. The random-
direction control does not rule this out.

**Revision.**
- After patching layer l, check that a probe at layer l+1 reads the patched value.
- Optional: learn the intervention direction with distributed alignment search (DAS) instead
  of taking the regression probe direction.
- Cite Makelov et al. and Zhang & Nanda, "Towards Best Practices of Activation Patching"
  (ICLR 2024).

---

## R4 — The fix experiment doesn't yet test "the diagnosis tells you how to fix it"  *(adopted)*

**Problems.**
- Sensing-side fix bundles three changes (aux loss, longer H, oversampling); oversampling
  alone may explain any gain — and "uniform over same range" already covers the hole.
- Beating uniform baselines doesn't show the *diagnosis* mattered.
- Skill-side fine-tuning starts from a trained policy; budget comparisons must count
  pretraining steps.

**Revision.**
- **Crossover:** apply *both* fixes to *every* diagnosed policy. Success = the diagnosis-matched
  fix improves more than the mismatched one (and beats baselines).
- Ablate the sensing-side components separately.
- Add a **"blind oversampling"** baseline: oversample rare/hole values without any diagnosis.
- Equal budget = total env steps including pretraining.

**Proposal edits:** §3.5 and H4.

---

## R5 — Design gaps  *(adopted)*

- **Identifiability point in §2 doesn't apply:** we randomize one property per policy, so low
  friction and weak motors are never confused within a policy. Drop the point or add one jointly
  randomized run (optional, see 06). The real issue is **observability within one property**: at
  high friction nothing slips, so 0.8 vs 1.5 look the same and the probe will saturate. Report
  probe R² **per region**, not only overall; frame "estimate" accordingly.
- **Decisive layer may be trivial:** standard MLPs have ~3 hidden layers (512-256-128); the answer
  may just be "the last one". For the GRU, the "layer" is the hidden state (persists in time).
  State up front what result would be interesting (e.g., a readable-but-not-used layer; the
  decisive layer moving with H or architecture).
- **Gait gap may be too small:** robust policies may walk nearly the same on low/high μ →
  "fraction of gap closed" divides by ~0. Choose donor pairs with a large gait gap; also report
  action-space change.
- **H = 1 (no memory) is a control**, not a data point: no estimate possible, nothing to patch;
  present it as a sanity floor.
- **H3 needs a rationale:** one could argue the reverse — beyond range estimates saturate, so
  misjudgment might dominate there. State why we expect the stated direction.

---

## Engineering risks raised in review

- **Replay determinism first:** an unpatched replay from a saved state must reproduce the fall
  exactly (deterministic mean action, identical command/push RNG). In MJX the state is a pytree,
  so save/restore is trivial; GPU determinism still needs `XLA_FLAGS=--xla_gpu_deterministic_ops=true`
  and a test.
- **Scope:** 3 properties × 3 architectures × windows × seeds × 4 regions + 2 fixes + 2 baselines is
  a lot. Do the full pipeline on friction with the Go1 first; extend to mass and motor strength
  after (natural midterm checkpoint).

## Small items for the proposal text

- §3.5 sensing-fix sentence is garbled ("…more evidence to work with and we oversample…").
- "high confidence intervals" → "95% (bootstrap) confidence intervals".
- Double-check Luo et al. 2026 arXiv ID (2608.19955).
- Give provisional values for τ_probe and τ_agree (see 06).
- §5/§6: name MuJoCo Playground + Go1; patching tooling → JAX interventions, not PyTorch hooks.
