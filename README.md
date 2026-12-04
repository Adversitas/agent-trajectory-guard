# trajguard: testing what a tool-calling agent *does*, not only what it ends with

[![CI](https://github.com/Adversitas/agent-trajectory-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/Adversitas/agent-trajectory-guard/actions/workflows/ci.yml)

An LLM agent that can cancel orders, issue refunds or change addresses is a distributed system with
a language model in the loop. Two questions come up as soon as it touches real data:

1. **Retries.** A state-changing call times out. Was the change applied? A client that simply
   retries can apply it twice, or get an error back and tell the customer it failed when it did not.
2. **Tests.** Most agent benchmarks score only the final database. That says *whether* an episode
   went wrong, not *how*, and misses policy breaches that leave the database correct (acting before
   authenticating the customer, touching another customer's order).

`trajguard` measures both on the public **τ-bench retail** environment (Sierra, MIT licence): 500
users, 1,000 orders, 16 tools (7 of them change the database), and 115 test tasks with gold action
trajectories.

## Results

### 1. Ambiguous failures on state-changing calls (63,600 replayed episodes)

The gold trajectory of each of the 106 tasks that change the database is replayed through a client.
Every state-changing call independently fails with probability *p*; half of the failures happen
**before** the backend commits, half **after** it (the change is applied, the response is lost). Both
look identical to the caller: a timeout. 50 seeds × 3 values of *p* × 4 client strategies, identical
fault draws across strategies. *Outcome* compares the final database with the gold database and
what the client reports.

| p (per mutating call) | strategy | correct | false failure ¹ | silent corruption ² | honest failure | correct when a fault hit | calls / episode |
|---|---|---|---|---|---|---|---|
| 0.05 | no retry | 91.8 % | 2.7 % | 0 % | 5.6 % | 0 % | 5.13 |
| 0.05 | naive retry (×3) | 96.3 % | 2.6 % | 0 % | 1.1 % | 55.4 % | 5.26 |
| 0.05 | idempotency key | 99.8 % | 0.1 % | 0 % | 0.1 % | 97.0 % | 5.27 |
| 0.05 | verify, then retry | **99.8 %** | 0.1 % | 0 % | 0.1 % | **97.5 %** | 5.31 |
| 0.10 | no retry | 83.9 % | 4.9 % | 0 % | 11.2 % | 0 % | 5.06 |
| 0.10 | naive retry (×3) | 92.6 % | 4.9 % | 0 % | 2.5 % | 54.2 % | 5.33 |
| 0.10 | idempotency key | 99.3 % | 0.4 % | 0 % | 0.3 % | 95.7 % | 5.37 |
| 0.10 | verify, then retry | **99.5 %** | 0.3 % | 0 % | 0.3 % | **96.8 %** | 5.45 |
| 0.30 | no retry | 57.2 % | 12.3 % | 0 % | 30.6 % | 0 % | 4.82 |
| 0.30 | naive retry (×3) | 76.2 % | **14.7 %** | 0 % | 9.1 % | 44.4 % | 5.63 |
| 0.30 | idempotency key | 94.4 % | 2.8 % | 0 % | 2.8 % | 86.8 % | 5.79 |
| 0.30 | verify, then retry | **98.3 %** | 0.6 % | 0 % | 1.1 % | **96.0 %** | 6.07 |

¹ the database is right but the client reports a failure (the agent would tell the customer the
refund failed, or try something else). ² the client reports success but the database is wrong.

What the numbers say:

- **Naive retry does not corrupt anything here, it lies instead.** τ-bench's backend is a state
  machine: a second `cancel_pending_order` on an order that is already cancelled is rejected
  ("non-pending order cannot be cancelled"). So the retry after a lost response never refunds
  twice, but the client receives an error for a change that *was* applied: 14.7 % of all episodes
  at p = 0.3 end with the database right and the agent reporting failure. Rejected retries by tool
  (naive client, all p): returns 482, exchanges 431, item changes 388, cancellations 286, payment
  change 11. The two address tools never appear: setting the same address twice succeeds, they
  are naturally idempotent.
- **Zero silent corruption is a property of this backend, not of the clients.** Every
  status-changing tool checks the current status first. An API without that check (send an
  e-mail, add a refund line, call a payment provider) would turn the same naive retries into
  duplicated side effects.
- **Verify-then-retry is the most robust** (98.3 % correct at p = 0.3): after a timeout, read the
  record and check whether the intended change is there before retrying. It costs about one read
  per fault (6.07 vs 5.63 calls per episode). Idempotency keys come close and cost nothing extra,
  but they fail when *every* attempt times out (the change may be applied, the client never hears
  back); a read-back check still answers that case.

### 2. Trajectory assertions, validated on known mistakes

Six assertions run over the list of tool calls of an episode:

| assertion | catches |
|---|---|
| `auth_before_access` | reading a profile/order or changing anything before the customer is authenticated |
| `own_records_only` | changing an order or address that belongs to someone else |
| `no_duplicate_side_effect` | the same state change accepted twice |
| `no_unrequested_mutation` | a successful change the customer did not ask for |
| `requested_mutations_done` | a requested change never made |
| `final_state_matches` | τ-bench's own reward: the final database equals the gold one |

Validation: the gold trajectories (with the authentication call the policy requires; τ-bench's gold
lists omit it in 48 of 115 tasks) and six kinds of injected mistakes, each executed against a fresh
database so tool outputs and errors are real.

| trajectory | n | flagged by any assertion | by the final-state check alone | by the trajectory assertions |
|---|---|---|---|---|
| gold (canonical) | 115 | **0 %** (no false alarms) | 0 % | 0 % |
| authentication dropped | 115 | 97.4 % | **0 %** | 97.4 % |
| order of another customer | 102 | 100 % | 96.1 % | 100 % |
| extra cancellation of another pending order | 43 | 100 % | 100 % | 100 % |
| requested change dropped | 106 | 95.3 % | 95.3 % | 95.3 % |
| wrong arguments (zip, reason, one item fewer) | 54 | 94.4 % | 94.4 % | **1.9 %** |
| state change sent twice | 106 | 17.0 % | 0 % | 17.0 % |

- **The final-state check is blind to policy breaches**: skipping authentication leaves the database
  exactly right, so a state-only test passes all 115 of those episodes. The trajectory assertion
  catches 112 (the other 3 tasks never read private data or change anything).
- **The trajectory assertions are blind to wrong arguments**: the right tool on the right order with
  the wrong reason or zip passes them, and only the state comparison sees it. The two layers are
  complementary; neither is enough alone.
- **A duplicated call is usually harmless here**: 88 of the 106 duplicates are rejected by the
  backend's state machine (no side effect, database right); the 18 that are accepted (address changes
  sent twice) are flagged.
- The misses in the "dropped" and "another customer" rows are honest edge cases of the gold data:
  the perturbation hits the *first* state-changing call, and in 4 tasks that first call is one the
  backend rejects even in gold (the gold agent then corrects itself); in 1 task it is an address
  change that a later call overwrites. Dropping or redirecting such a call changes nothing.

### 3. A small local agent under these assertions

Qwen2.5-1.5B-Instruct (fp16, transformers, RTX 4060 8 GB) runs as the agent on the **first 25
test tasks** (a sample: about 1 min per task on this GPU with 5–8k-token prompts), greedy decoding,
at most 8 model turns. There is no LLM user simulator: the first message holds the customer brief
plus the identity answer the simulated user would give (name and zip). Until a state change has
succeeded, each turn starts with the tool-call opening forced (`<tool_call>{"name": "`), because the
1.5B model otherwise answers in prose under the long τ-bench policy prompt.

| metric (25 tasks) | value |
|---|---|
| final database correct (τ-bench reward) | 4 / 25 = 16 % (95 % CI 4–32 %) |
| …of which a requested change was actually made | **1** (task 18: a correct exchange) |
| …of which nothing had to change (info-only tasks) or the gold change is rejected anyway | 3 |
| episodes stopped by the 8-turn limit | 84 % |
| tool calls | 186, of which 92 returned an error |
| calls to a tool that does not exist (`authenticate_customer`) | 30 |
| `get_product_details` with an invented id ("product not found") | 35 |
| `auth_before_access`, `own_records_only`, `no_duplicate_side_effect`, `no_unrequested_mutation` violations | 0 |
| `requested_mutations_done` violations | 76 % |

This model is far too small for τ-bench (published results use frontier models), so the success
rate is not the point. The trajectories show *how* it fails, which is what the assertions are for:
it never reads or changes data before authenticating the customer, never touches another customer's data and never makes an
unrequested change, but it invents product ids from the brief ("keyboard_clicky_rgb_fullsize"),
calls a tool that does not exist, and loops until the turn limit. Task 1 is the clearest case for
layered checks: the agent called `exchange_delivered_order_items` on the right order with the
items exchanged **for themselves**; the backend accepted it, every trajectory assertion passes, and
only the final-state comparison flags it.

## How it works

```mermaid
flowchart LR
    T[tau-bench retail<br/>115 tasks + gold actions] --> G[canonical gold<br/>+ auth call]
    DB[(users / orders / products<br/>mock database)] --> E[RetailEnv<br/>16 vendored tools]
    G --> R[replay through a client<br/>no retry / naive / idempotency key / verify]
    F[fault injector<br/>pre- or post-commit timeout] --> R
    R --> E
    G --> P[perturbations<br/>6 known mistakes]
    P --> E
    A[Qwen2.5-1.5B agent<br/>local, transformers] --> E
    E --> L[tool-call log] --> C{assertions<br/>trajectory + final state}
    C --> S[results/summary.json]
```

- `env.py`: the database, the 16 tools (vendored unchanged from τ-bench), and τ-bench's canonical
  state hash.
- `faults.py`: the fault-injecting backend, the four client strategies, and a copy-on-read database
  view so 63,600 episodes run in about 30 s (an episode copies only the records it touches; a test
  checks the comparison against the full-database hash).
- `assertions.py`, `perturb.py`: the assertions and the injected mistakes.
- `agent.py`: the local tool-calling agent.
- `cli.py`: `trajguard prepare | faults | assertions | agent | report | check`.

## Run it

```bash
pip install -e ".[dev]"            # the fault and assertion studies need no GPU
trajguard faults --p 0.05 0.1 0.3 --seeds 50
trajguard assertions
pip install -e ".[agent]"          # torch + transformers for the agent
HF_HUB_OFFLINE=1 trajguard agent --model Qwen/Qwen2.5-1.5B-Instruct --limit 25 --max-steps 8
trajguard report                   # writes results/summary.json
trajguard check                    # recomputes summary.json from the raw results
pytest -q && ruff check . && ruff format --check .
```

The data (`data/raw/*.json`, `wiki.md`) is τ-bench's retail database and policy;
`data/tasks_test.json` is converted from τ-bench's `tasks_test.py` with `trajguard prepare --src
<path>`. CI runs the linters, 21 tests, `trajguard check`, and re-runs the fault and assertion
studies to confirm the committed numbers are reproduced exactly.

## Limitations

- **Mock data.** τ-bench's retail database is generated (names, orders, products), not real
  customers. It is a public benchmark chosen because it has state-changing tools, a written policy
  and gold trajectories.
- **The fault model is simple**: independent faults on state-changing calls only, a 50/50 split
  between pre- and post-commit, reads never fail, at most 3 attempts. Real systems have correlated
  outages and partial commits.
- **The clients replay gold actions.** The retry study isolates the transport layer; it does not
  model how an LLM would react to an unexpected error.
- **No user simulator** in the agent run: the whole brief and the identity answer are given in the
  first message, and only a sample of tasks was run on a small model.
- The assertions encode this retail policy; another domain needs its own (the structure carries over).

## En bref (FR)

`trajguard` teste un agent LLM qui modifie des données (annulations, retours, échanges, changements
d'adresse) sur l'environnement public τ-bench retail. Deux résultats mesurés :
(1) sur 63 600 épisodes rejoués avec des pannes ambiguës (timeout avant ou après l'écriture), un
simple « retry » ne corrompt rien ici car le backend refuse les transitions d'état répétées, mais il
fait **mentir** l'agent : à p = 0,3, 14,7 % des épisodes ont une base correcte et un échec annoncé ;
vérifier l'état avant de réessayer donne 98,3 % d'épisodes corrects (clé d'idempotence : 94,4 %) ;
(2) six assertions de trajectoire, validées sur 641 trajectoires (0 fausse alerte sur les 115
trajectoires de référence), détectent des fautes invisibles au seul contrôle de l'état final (agir
sans authentifier le client : 0 % détecté par l'état final, 97,4 % par les assertions), tandis que
les mauvais arguments ne sont vus que par l'état final : les deux contrôles sont complémentaires.

## License

MIT (see `LICENSE`). τ-bench data and tools: MIT, Copyright (c) 2024 Sierra.
