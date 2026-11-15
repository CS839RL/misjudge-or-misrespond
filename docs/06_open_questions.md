# 06 — Open questions

Undecided items. When one is decided, move the decision into the relevant doc and strike it here
with the date.

| # | Question | Notes / leaning | Needed by |
|---|---|---|---|
| Q1 | Property ownership: who owns μ, Δm, k? | Team to decide | M6 |
| Q2 | Training stack for the GRU | Brax PPO is feed-forward. Options: own recurrent PPO in JAX; rsl_rl via a Playground torch wrapper (verify it exists); other JAX lib | M5 |
| Q3 | Exact friction ranges, hole and rare-band location/width, ρ_rare | Set in M3 pilot so falls are frequent but not universal | M3 |
| Q4 | τ_probe and τ_agree values | Provisional suggestion: τ_probe = 0.7 on common region; τ_agree = 0.8 (also report κ) — team to confirm | Proposal revision |
| Q5 | Discount γ | **Checked (M0):** Playground's Brax PPO config for Go1 uses γ = **0.97**; its rsl_rl config uses 0.99; proposal says 0.99. Leaning: keep 0.97 (the tuned value the stock policy is known to walk with) and fix the proposal text — team to confirm | M1 |
| Q6 | Motor-strength implementation | **Checked (M0):** Go1 actuators are position servos with Kp = 35 in the actuator and Kd = 0.5 as passive *joint damping* (not in the actuator); torque limits ±23.7 / ±35.55 N·m. Scaling "kp and kd" would scale passive damping too. Options: scale Kp (gain + bias) and the torque limit by k, leaving damping; or scale actuator output after the PD law. Decide with the motor-strength owner | M6 |
| Q7 | Keep other stock DR (sensor noise, joint offsets, inertia) on? | Stock DR (verified): floor μ U(0.4,1.0), torso mass +U(−1,1) kg, all link masses ×U(0.9,1.1), CoM ±5 cm, joint offsets ±0.05, joint friction ×U(0.9,1.1), armature ×U(1,1.05); sensor noise is separate (env config). The mass terms must be off for μ and k policies (locked decision 5). Leaning: keep sensor noise, turn off all other dynamic DR. **Default implemented (2026-11-15)** in `drdiag.envs.friction` — team to confirm ("M1 Settings: Recommendations" doc) | Before M3 |
| Q8 | Is a 3-hidden-layer MLP deep enough for an interesting decisive layer? | Maybe try 4–5 narrower layers as a variant | M4 |
| Q9 | H3 rationale (why misjudgment higher in rare/hole than beyond) | Write the argument or revise the hypothesis | Proposal revision |
| Q10 | Optional jointly-randomized run (μ and k together) to test identifiability | Only if time permits; otherwise drop the point from §2 | Proposal revision |
| Q11 | Learn intervention direction with DAS? | Optional robustness check for R3 | M4+ |
| Q12 | Δ values for replay start | Start with {0.25, 0.5, 1.0} s | M4 |
| Q13 | Random-direction control in per-fall diagnosis | A gait near a fall is chaotic — a small, unrelated nudge to h may also avert it. Proposal: per fall, K random directions with ‖Δh‖ matched to Variant A; A counts as a save only if A saves and ≤ x% of random patches do. Not yet in CLAUDE.md §5 | M4 |
| Q14 | Which teacher decides "unrecoverable" in the hole? | A teacher trained with the same sampler has never seen hole values either and may fall for the *same* reason as a misresponse → true misresponses get dropped as unrecoverable. Option: a separate "oracle" teacher trained on the full range without the hole for recoverability; keep the hole-trained RMA teacher for the ẑ→z ground truth. 02 R2's caveat currently mentions only beyond-range | M4 |
| Q15 | Labels for outcome combinations not in the table | e.g. A fails, B fails, whole-layer patch saves; or only the lower B neighbour ever saves (conservative-gait effect, R1). Proposal: explicit INCONCLUSIVE label + report the pattern | M4 |
| Q16 | Crossover: what is "the diagnosis-matched fix" for a policy with mixed labels? | Rule needed before M7: e.g. majority label over rare/hole falls, or a share threshold; or apply per region | M7 |
| Q17 | Fall definition in practice | Stock scene is feet-only (trunk can't touch floor), termination is upside-down only. Options: (a) full-collision scene (`scene_mjx_fullcollisions_flat_terrain.xml`) + trunk–floor contact; slower collision. (b) feet-only scene + trunk height < h_min or tilt > θ_max. Must be the same in training and evaluation. **Default implemented (2026-11-15): (b)**, h_min 0.15 m, θ_max 60° as placeholders (`drdiag.envs.go1`); calibrate with `scripts/m1_env_checks.py` on the stock policy — team to confirm | Before M3 |
| Q18 | DR per env (fixed for the run) vs per episode | Stock wrapper samples θ once per env at construction. Fine for uniform DR; for rare bands it means a fixed handful of envs (e.g. a 0.1-wide band at ρ_rare = 0.05 in a 1.0-wide range ≈ 0.5% of envs ≈ 40 of 8192, each with one fixed μ). Per-episode resampling needs our own wrapper (vmapped model swap on reset). Also affects how "oversampling" fixes are implemented. **Default implemented (2026-11-15): per episode** (`drdiag.envs.friction`, μ in `state.info`) — team to confirm | Before M3 |
| Q19 | Gait-phase signal for matching | No phase clock in obs. Use foot-contact timing (env tracks `last_contact`, `feet_air_time`), e.g. phase = time since FR touchdown / stride period | M4 |
| Q20 | Activation / action distribution | Brax defaults: swish + tanh-normal; docs said ELU. Leaning: keep Brax defaults (the stock policy is tuned with them); record in configs | M2 |
