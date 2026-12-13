# Methodology

Vanguard-FL is a secure aggregation protocol for federated learning. A server trains a shared model from client updates without seeing any individual update, tolerates clients dropping out mid-round, and releases only a differentially private sum. The protocol is organised in four phases per round: canonical setup and key exchange, local training and sparsification, noised double-masking, and dropout recovery. This chapter specifies each phase, the parameter analysis that makes it safe, the privacy accounting, and the evaluation design.

## 1. Notation

| Symbol | Meaning |
|---|---|
| N, u, v | number of clients; client identifiers |
| r | round index |
| U_r | canonical roster of active clients in round r |
| β_r | public random beacon for round r |
| k, t | neighbourhood degree; Shamir reconstruction threshold |
| N(u) | neighbourhood of client u, \|N(u)\| = k |
| γ | assumed fraction of corrupt clients colluding with the server |
| ε_r, ε_p | per-round failure budgets for robustness and privacy (both 10⁻⁶) |
| L, λ | minimum surviving cohort; minimum surviving fraction |
| d, ρ, m | model dimension; sparsity ratio; retained coordinates, m = max(1, round(ρd)) |
| W_r, h_r | global model at round r; its hash |
| Δ_u, e_u | local update of client u; its error-feedback residual |
| C_r | L2 clip bound in force at round r |
| z_u | clip indicator, z_u = 1{‖Δ_u‖₂ ≤ C_r} |
| b_u | per-round self-mask seed of client u |
| (sk_u, pk_u) | per-round X25519 mask keypair |
| (ck_u, cpk_u) | long-lived X25519 communication keypair |
| (gk_u, gpk_u) | long-lived Ed25519 signing keypair |
| s_uv | pairwise mask seed of clients u and v |
| P | Shamir prime field, P = 2²⁵⁶ − 189 |
| q | mask modulus, q = 2³² |
| α | quantisation scale |
| κ | noise multiplier: total noise standard deviation on the sum is κ·C_r |
| L_h | noise cohort: clients whose noise is guaranteed honest |
| S, D | surviving and dropped clients of round r |

Two moduli are used deliberately. Secret sharing needs a prime field so that every nonzero element is invertible and Lagrange interpolation is defined; P sits just above 2²⁵⁶ so that any 32-byte secret is one field element, and secrets are drawn below P by rejection sampling rather than reduced. Mask arithmetic uses q = 2³², a power of two, so masks cancel by native unsigned wraparound.

Each client holds three independent keypairs. The mask key sk_u is deliberately recoverable and is secret-shared. The communication key ck_u only seals shares in transit. The signing key gk_u authenticates every message the client sends.

## 2. Threat Model

- **Server: malicious.** It may choose the roster, discard payloads, misreport dropouts, equivocate between clients, and try to isolate a single client. It cannot break X25519, Ed25519, AES-GCM or SHA-256.
- **Clients: honest-but-curious.** Up to a fraction γ may collude with each other and with the server. They follow the protocol but pool what they observe, including their own masks and noise.
- **Randomness.** The beacon is public and unpredictable before the roster is fixed. This assumption is load-bearing: it is what stops the server from choosing the communication graph.
- **Out of model.** Clients submitting adversarially crafted updates (Section 8).

## 3. Phase 1: Canonical Setup and Key Exchange

**Beacon establishment.** The beacon is derived from public randomness R_r (drand or a block hash) as β_r = H("vanguard-beacon-external" ‖ r ‖ R_r). A beacon the server generated itself would let it redraw until a chosen victim's neighbourhood suited it. Where no external source exists, a commit–reveal fallback is used: each client commits H(ρ_u ‖ n_u) inside its key advertisement and reveals (ρ_u, n_u) after the roster is fixed, and β_r = H(r ‖ ⊕_u ρ_u). The last client to reveal retains a two-outcome bias, which is stated as a limitation.

**Key advertisement.** Client u generates (sk_u, pk_u) and b_u for the round and sends A_u = (u, pk_u, cpk_u, gpk_u, c_u, Sign_{gk_u}("advert" ‖ r ‖ u ‖ pk_u ‖ cpk_u ‖ c_u)), where c_u is the beacon commitment under the commit–reveal fallback and empty otherwise. The identifier is inside the signed message, so a valid advertisement cannot be filed under another client's slot, and the commitment is inside it, so the server cannot replace a client's beacon contribution with its own.

**State broadcast.** The server sends every client the canonical roster U_r, β_r, k, t, L, λ with its signature over (r, U_r, β_r, k, t, L, λ), together with the advertisements of that client's k neighbours. The server can compute the neighbourhoods itself because the topology below is a public function of the signed values. Under the commit–reveal fallback every client receives all advertisements, since β_r depends on every commitment. Sending only neighbours' advertisements makes the setup download 4 bytes per roster entry plus about 164 bytes per neighbour, instead of 164 bytes for every client in the round.

**Setup verification.** Before acting, client u verifies the server's signature; verifies β_r against the public source (under commit–reveal, first verifying every advertisement so that the commitments are authentic); and checks the server's parameters against values it computes or agreed itself:

- k ≥ k_min(N) = ⌈ln(ε_p / N) / ln γ⌉, the smallest degree at which the privacy bound below can hold at all;
- t ≥ t_min(k), the smallest t with Pr[Binom(k, γ) ≥ t] ≤ ε_p / N;
- L ≥ L_agreed and λ ≥ λ_agreed, agreed out of band (default L = max(10, ⌈N/2⌉), λ = 0.5).

After deriving the topology below, client u verifies the advertisement of each of its k neighbours and that it sits under the identifier it claims; a missing or invalid neighbour advertisement is a violation. Checking only neighbours loses nothing: u uses no other client's keys, and since advertisements are authenticated only by keys the clients present themselves, a malicious server could produce valid-looking advertisements for non-neighbours anyway. The cost per client is k signature checks instead of N.

Any failure is a protocol violation and the client stops. The verified advertisements are the only copy of key material the protocol trusts.

**Deterministic topology.** Every client derives the same permutation of U_r from H("vanguard-topology" ‖ |U_r| ‖ U_r ‖ β_r), using a Fisher–Yates shuffle driven by an AES-CTR keystream with rejection sampling, so that clients on different platforms cannot disagree. The permuted identifiers are laid on a ring and client u takes positions i ± 1, …, i ± ⌊k/2⌋, plus the antipodal position when k is odd. This is the Harary graph H_{k,N}: exactly k-regular and k-connected. When kN is odd no k-regular graph exists and k is reduced by one.

**Key agreement.** For each neighbour v, client u computes s_uv = HKDF(X25519(sk_u, pk_v), "pairmask" ‖ r), with pk_v taken from v's verified advertisement.

**Secret sharing.** Client u splits b_u and sk_u into Shamir shares of threshold t over P, one pair per neighbour. Each pair is sealed with AES-GCM under a key derived from X25519(ck_u, cpk_v), with (r, u, v) as associated data, so the server can relay but not read, replay or misattribute a share.

**Parameter selection.** (k, t) is the smallest pair with k ≥ k_min(N) satisfying both

- robustness: Pr[Binom(k, 1 − δ) < t] ≤ ε_r / N, where δ is the design dropout rate;
- privacy: Pr[Binom(k, γ) ≥ t] ≤ ε_p / N.

Both are exact binomial tails, union bounded over the N clients so that each statement is about the whole round. A threshold chosen only to exceed the coalition's expected size, t > γk, is not enough: at N = 100, δ = 10% and γ = 0.2 such a rule gives (k, t) = (19, 4), and a coalition then holds at least t shares of a given client with probability 0.54, so about 54 of 100 clients can be unmasked without the server's help. The tail rule gives (46, 27), with probability below 10⁻⁸ per client.

The two bounds pull in opposite directions: robustness needs t well below (1 − δ)k, privacy needs t well above γk, and both margins grow as √k. They are therefore jointly infeasible for small cohorts. When no pair satisfies both, the configuration is rejected rather than approximated. At γ = 0.2 and ε_r = ε_p = 10⁻⁶:

| N | 0% dropout | 10% dropout | 30% dropout |
|---|---|---|---|
| 24 | (11, 11) | infeasible | infeasible |
| 50 | (12, 12) | (44, 26) | infeasible |
| 100 | (12, 12) | (46, 27) | infeasible |
| 500 | (13, 13) | (51, 30) | (120, 53) |
| 1000 | (13, 13) | (53, 31) | (124, 55) |

At zero dropout the search returns t = k, which tolerates no dropout at all. That is an artefact of the vacuous robustness bound and is not used as an operating point.

## 4. Phase 2: Training and Sparsification

**Model broadcast.** The server broadcasts W_r, its hash h_r = H(r ‖ W_r), the sparsity seed ζ_r = H(β_r ‖ "randk" ‖ r) and the clip bound C_r. Deriving ζ_r from the beacon stops the server from choosing which coordinates it observes.

**Local training.** Client u starts from W_r, runs E epochs of SGD on its own data, and forms Δ_u = (W_u^local − W_r) + e_u, where e_u is the residual carried from earlier rounds.

**L2 clipping.** Client u records z_u = 1{‖Δ_u‖₂ ≤ C_r} and scales Δ_u′ = Δ_u · min(1, C_r / ‖Δ_u‖₂). Clipping comes before sparsification: the retained slice of a clipped vector has norm at most C_r, which is the sensitivity the privacy analysis needs, and z_u then depends on the client's data rather than on ρ.

**Rand-K sparsification.** All clients derive the same index set I_r = RandK(ζ_r, d, m) by a partial Fisher–Yates shuffle over an AES-CTR keystream and keep g_u = Δ_u′[I_r]. Rand-K rather than Top-K: masks only cancel if every client keeps the same coordinates, and a Top-K set would itself reveal which parameters a client's data moves.

**Error feedback.** Coordinates outside I_r stay in e_u and are added to the next round's update, so sparsification defers information rather than discarding it.

## 5. Phase 3: Noised Double-Masking

**Quantisation.** g_u is encoded into Z_q at scale

  α = ⌊ (q/2 − 1 − N) / (N·C_r + h·κ·C_r·√(N / L_h)) ⌋,  h = 8.

The first term of the denominator bounds the signal on any coordinate of the sum; the second reserves h standard deviations for the noise of all N clients; the −N in the numerator covers one rounding unit per client. Values are rounded randomly, ⌊αx⌋ + Bernoulli(αx − ⌊αx⌋), which is unbiased. When noise is added, rounding is conditional: the client re-rounds until

  ‖Q(g_u)‖₂² ≤ B² = min{ (αC_r + √m/2)², α²C_r² + m/4 + √(2 ln(1/β))·(αC_r + √(m/2)) },  β = e^{−1/2},

which bounds the sensitivity of what the client sends (Section 6.5).

**Noise generation.** Client u adds ν_u ~ Skellam to every transmitted coordinate, where Skellam(μ, μ) = Poisson(μ) − Poisson(μ) has variance 2μ, with

  μ = (κ·α·C_r)² / (2·L_h).

The noise cohort L_h = L − ⌈γN⌉ is the number of survivors guaranteed honest: every accepted round has at least L survivors, of which at most ⌈γN⌉ are corrupt, and a corrupt client can reveal its own noise to the server. Skellam noise is exactly closed under summation, so the honest survivors alone contribute total variance at least (κ·α·C_r)², that is, standard deviation κ·C_r after decoding. More survivors only add noise.

**Clip indicator.** Under the quantile clip strategy the payload carries z_u in coordinate m + 1, with its own noise ν′_u of variance σ_b² / L_h (default σ_b = max(1, L_h / 20)). When noise is on and the clip is fixed or follows a public schedule, the indicator is not needed and the client sends 0, so it costs no privacy.

**Mask generation.** Client u expands PRG(b_u, "selfmask" ‖ r) and PRG(s_uv) for each neighbour to m + 1 coordinates. The PRG is HKDF-SHA256 into an AES-256-CTR keystream. The round index is in every label, so masks are independent across rounds. The keystream does not depend on the model: binding it to h_r would let a server send two clients slightly different models and break the cancellation of their shared mask. Model consistency is enforced by signature instead.

**Payload.**

  x_u = ( Q(g_u) + ν_u ‖ z_u + ν′_u )

  y_u = x_u + PRG(b_u, "selfmask" ‖ r) + Σ_{v ∈ N(u)} sgn(u, v)·PRG(s_uv)  (mod q)

where sgn(u, v) = +1 if u < v and −1 otherwise, so each pairwise mask cancels in the sum. Because the noise is inside the mask, the server only ever sees the noised sum: the guarantee is central differential privacy without a trusted aggregator.

**Transmission.** Client u sends (y_u, h_r, σ_u) with σ_u = Sign_{gk_u}("payload" ‖ r ‖ h_r ‖ H(y_u)), which binds the signature to both the model and the payload.

## 6. Phase 4: Dropout Recovery and Privacy Accounting

### 6.1 Integrity check and roster

The server discards payloads for the wrong round, for a model other than the one it broadcast, or whose signature fails under the client's verified signing key. The remaining clients form S; the rest of U_r form D. The server broadcasts the signed roster (S, D).

### 6.2 Verification and share release

Each surviving client verifies the roster signature and checks that it has not already answered a different roster this round, that S ∩ D = ∅ and S ∪ D ⊆ U_r, and that |S| ≥ L and |S| ≥ λ|U_r|. Without the cohort check a server could accept one payload, declare every other client dropped, and receive shares of the victim's self-seed alongside shares of every other client's mask key, recovering that one update in the clear. On success the client releases:

- for w ∈ S, its share of b_w;
- for w ∈ D, its share of sk_w. One key share per dropout replaces k pairwise seeds; the server recomputes s_wv = HKDF(X25519(sk_w, pk_v), "pairmask" ‖ r) for each surviving neighbour v.

No client ever releases both kinds of share for the same target. Together with the single-roster rule, this stops the server from obtaining both the material to remove a client's self-mask and the material to rebuild its pairwise masks.

### 6.3 Reconstruction

For every survivor, and for every dropout with at least one surviving neighbour, the server needs t shares. It reconstructs each secret by Lagrange interpolation at x = 0. The Lagrange basis depends only on which shareholders contributed, so it is cached across targets and rounds, cutting the per-secret cost from O(t²) to O(t). The server then subtracts every self-mask and the uncancelled pairwise masks of dropped clients, decodes the sum as signed integers modulo q, and divides by α. The noise is not removed. The model moves by the mean over S of the decoded sum, placed back on the coordinates I_r.

**Abort condition.** If any required secret has fewer than t shares, the round is abandoned and no aggregate is produced. A partial sum over a server-chosen subset is never released. The model and the residuals stay as they were, and clients retrain from the same model in the next round.

### 6.4 Clip update

Under the quantile strategy the server decodes the noised count Ẑ = Σ_{u∈S} z_u + noise as a signed integer and sets

  C_{r+1} = max(C_min, C_r · exp(−η·(clamp(Ẑ / |S|, 0, 1) − τ))),

with target quantile τ = 0.5, step η = 0.2 and C_min = 10⁻³. The bound moves toward the τ-quantile of update norms using only the noised total, so no individual norm is disclosed. The fixed strategy keeps C_r constant and the decay strategy uses a public schedule C_{r+1} = max(C_min, 0.99·C_r); neither needs the indicator.

### 6.5 Privacy accounting

Adjacency is the addition or removal of one client (user-level privacy). Under conditional rounding, one client's transmitted vector has L2 sensitivity Δ₂ = B and, being an integer vector, L1 sensitivity Δ₁ = min(√m·B, B²). The guaranteed noise variance on each coordinate of the sum is V = (κ·α·C_r)². Each completed round is (λ, ε(λ))-Rényi DP with

  ε(λ) = λΔ₂² / (2V) + min{ ((2λ − 1)Δ₂² + 6Δ₁) / (4V²), 3Δ₁ / (2V) }

for the gradient coordinates (Agarwal, Kairouz and Liu, Corollary 3.6), plus the same expression with Δ₁ = Δ₂ = 1 and V = σ_b² for the indicator when it is sent. Rényi DP is composed over the completed rounds by summation; an abandoned round releases nothing and spends nothing. The total is converted once to (ε, δ)-DP by

  ε = min_λ [ ε_total(λ) + ln((λ − 1)/λ) − (ln δ + ln λ)/(λ − 1) ]

over integer orders λ ∈ {2, …, 256, 320, 384, 512, 768, 1024} (Canonne, Kamath and Steinke), and reported at δ = 10⁻⁵.

**Calibration.** Given a target ε and a planned number of rounds T, κ is the smallest value with ε(κ, T) ≤ ε_target, found by bisection on a log scale over [10⁻³, 10³]. α depends on κ through the headroom term and is recomputed at every step.

## 7. Evaluation

### 7.1 Baselines

All baselines share the same pipeline: clip the full update, Rand-K with beacon-derived indices, quantise, sum, error feedback. Each comparison therefore changes one thing.

| Label | Configuration | Isolates |
|---|---|---|
| B0 | Plain FedAvg: no masking, the server sees each clipped, sparsified update (float32) | accuracy ceiling, cost floor |
| B1 | Bonawitz et al.: complete graph k = N − 1, t = ⌊k/2⌋ + 1, otherwise as B3 without the threshold floor | the O(N²) cost of a complete graph |
| B2 | Bell et al. style: O(log N) graph, mean rule t = ⌊γk⌋ + 1 subject to the same robustness bound, server-generated beacon, no cohort check, no client floors | what tail-bound parameters and client-side checks buy |
| B3 | Vanguard-FL without noise | cost of correct parameterisation alone |
| B4 | Vanguard-FL with distributed Skellam noise | the full protocol |
| B5 | Local DP: each client adds N(0, (κ_loc·C_r)²) to its own update and sends it in the clear | why distributed DP is worth the protocol |

B4 and B5 are compared at matched ε: each noise multiplier is calibrated separately to the same target over the same number of rounds, under the same adjacency. At equal ε the two multipliers come out almost equal, but B5 adds its noise once per client, so its aggregate is about √N times noisier.

### 7.2 Setup

The model is a small CNN on MNIST (two 5×5 convolutions with 16 and 32 channels, each followed by ReLU and 2×2 max-pooling, then a linear layer to 10 classes; d = 18,378 parameters). Clients run E = 1 epoch of SGD with learning rate 0.05, momentum 0.9 and batch size 32. Data is partitioned IID or by a Dirichlet distribution with α = 0.5. Unless stated otherwise: γ = 0.2, ε_r = ε_p = 10⁻⁶, L = max(10, ⌈N/2⌉), λ = 0.5, C_0 = 1, fixed clipping, δ = 10⁻⁵. Every baseline starts from the same initial model and sees the same batches.

**Axes.** N ∈ {100, 500, 1000}; dropout ∈ {0, 10%, 30%}; ρ ∈ {1, 0.25, 0.1}; IID and Dirichlet; ε ∈ {1, 2, 4, 8} for B4 and B5. Operating points are taken inside the feasible region of Section 3; excluded settings are reported as infeasible. B1 is limited to N ≤ 200 in the cost sweep because its cost is quadratic.

### 7.3 Metrics

- Test accuracy per round, and at a fixed round budget.
- Accuracy against ε at δ = 10⁻⁵ (B4 against B5).
- Computation per round, reported as time per client (mean and maximum over clients) and server time, with the server's setup, integrity check and reconstruction reported separately. The simulation runs all clients one after another on one machine, so its total elapsed time is the sum of every client's work and is not reported as protocol cost; in deployment the clients run in parallel.
- Model size d, varied explicitly in the cost experiment, beside the Rand-K ratio that sets how many coordinates are sent.
- Bytes per client per round, upload and download, computed from message sizes.
- Quantisation step N/α beside the noise standard deviation, to confirm the noise and not the rounding sets the error.
- Round abort rate against dropout, with and without the cohort check.
- Exposure: Pr[Binom(k, γ) ≥ t] and the expected number of clients a γ-coalition can unmask, under the mean rule and the tail rule.

### 7.4 Security experiments

- **Exposure and feasibility.** (k, t) under each rule for N ∈ {24, 50, 100, 500, 1000} and each dropout rate, with the exact binomial tails.
- **Abort rate.** Monte Carlo over the real topology: each client drops independently with the test rate, and a round aborts if the cohort check fails, any survivor has fewer than t live neighbours, or any dropout with a live neighbour has fewer than t. The model is cross-checked against the protocol implementation.
- **Attacks against each baseline.** Isolation (declare all but one client dropped); server-chosen beacon; lowered threshold (t = 2); lowered minimum cohort (L = 1). Each is run against the real protocol objects and recorded as blocked or succeeded, with the cosine similarity of any recovered update.
- **Cross-round differencing.** The server excludes a victim in odd rounds and includes it in even rounds; each pair's difference of aggregates estimates the victim's update, and averaging over pairs removes the other clients' retraining noise. The cosine similarity between the estimate and the true update is recorded against the number of pairs, with and without noise.
- **Clipper convergence.** The quantile clipper is run with the exact and the noised indicator on synthetic update norms, and the gap to the true quantile is recorded with the indicator's privacy cost.

### 7.5 Validation

The implementation is checked by 93 automated tests that need only numpy and cryptography. They cover the field, PRG, Shamir sharing and Lagrange cache; the topology's regularity and determinism; quantisation and Rand-K; the parameter search and the feasibility table above; end-to-end aggregation under early and late dropout; every attack above; the Skellam sampler's mean, variance and closure under summation; the accountant, which is never below and within 20% of the exact Gaussian privacy curve of Balle and Wang; conditional rounding, headroom, calibration; and agreement of the abort model with the protocol.

### 7.6 Implementation

Python 3 with numpy and the `cryptography` package (X25519, Ed25519, AES-GCM, AES-CTR, HKDF-SHA256); PyTorch for training. Clients and server are in-process objects; communication cost is measured from the sizes of the messages exchanged.

## 8. Limitations

- **Input validation.** Masking makes a payload indistinguishable from uniform noise, so no range check is possible. A malicious client can add an arbitrary vector to the aggregate. Verifiable input validation (EIFFeL) is the route and is out of scope.
- **Feasibility.** Robustness and privacy are jointly infeasible for small cohorts; for example, no (k, t) exists at N = 100 with 30% dropout. Operating points are chosen inside the feasible region and the excluded region is reported.
- **Privacy cost of adaptive clipping.** At small cohorts the default indicator noise is small and the indicator can take a large share of the budget; fixed clipping or a larger σ_b avoids this.
- **Beacon fallback.** Under commit–reveal, the last client to reveal can choose between two outcomes.
- **Noise sampling.** Noise is drawn from a PCG64 generator seeded by the operating system's random source. This is adequate in simulation, where the server never sees individual noise; a deployment should sample from a cryptographic generator.
- **Network.** Clients are simulated in-process; network latency is not modelled.

## References

- K. Bonawitz et al. Practical Secure Aggregation for Privacy-Preserving Machine Learning. ACM CCS 2017.
- J. Bell, K. Bonawitz, A. Gascón, T. Lepoint, M. Raykova. Secure Single-Server Aggregation with (Poly)Logarithmic Overhead. ACM CCS 2020.
- N. Agarwal, P. Kairouz, Z. Liu. The Skellam Mechanism for Differentially Private Federated Learning. NeurIPS 2021.
- G. Andrew, O. Thakkar, H. B. McMahan, S. Ramaswamy. Differentially Private Learning with Adaptive Clipping. NeurIPS 2021.
- C. Canonne, G. Kamath, T. Steinke. The Discrete Gaussian for Differential Privacy. NeurIPS 2020.
- B. Balle, Y.-X. Wang. Improving the Gaussian Mechanism for Differential Privacy: Analytical Calibration and Optimal Denoising. ICML 2018.
- I. Mironov. Rényi Differential Privacy. IEEE CSF 2017.
- A. Roy Chowdhury, C. Guo, S. Jha, L. van der Maaten. EIFFeL: Ensuring Integrity for Federated Learning. ACM CCS 2022.
- H. B. McMahan et al. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017.
- F. Harary. The Maximum Connectivity of a Graph. PNAS 1962.
