# Observability

The [README](../README.md#watching-it) shows `sous top` and the status line.
This is the reference: the daemon's log, the three status commands, and the
one line every served turn writes.

## The daemon log

The daemon writes one log, `~/.sous/daemon.log`, both streams. Every line
sous emits reads `2026-09-10T19:26:14.025Z INFO sous.api: …` — UTC
timestamp with milliseconds, then `INFO` (served or forwarded), `WARNING`
(a request sous refused: a 4xx, a 529, a client gone while queued, tools it
had to drop) or `ERROR` (a failure sous produced), then which part spoke.
Library lines (`uvicorn.error`, `huggingface_hub…`) take the same
shape, and `warnings.warn` arrives as `WARNING py.warnings`.
Earlier releases split stdout and stderr into `daemon.log` and
`daemon.err.log`; re-run `sous install-launchd` once — it boots the old job
out, waits up to 30 s for its daemon to free the lock, folds `daemon.err.log`
onto `daemon.log` (or only removes the old name when it was already a link to
`daemon.log`), removes it, writes the new plist and bootstraps it. That re-run
needs the daemon stopped first if it was started by hand (`sous serve`, the
normal case on a machine with no launchd job installed yet): finding the lock
still held, the command refuses and writes nothing — `sous stop`, then retry.
Once the old job is unloaded, a failure before the new one loads (a daemon
still exiting after the wait, a fold or plist write that fails) says the job
is unloaded and exits nonzero; fix the cause and re-run. A failed
`launchctl bootstrap` after the plist is written prints the bootstrap command
to run by hand and exits nonzero rather than claiming success.

## `sous status`, `sous top` and `sous statusline`

**`sous status`** prints the status document once: the engine, the turns in
flight and the last five turns.

**`sous top`** (or `sous status --watch`) is the event stream in a terminal —
open it beside a `sous claude` session and watch a subagent's order go from
the rail to the plate — a perforated slip with a timer dial, a pixel chef
whose face is the state, the walk-in's counters, and the recent orders:

![sous top at 100×30: the order slip mid-decode with a second order queued, THE LINE with the chef, and the recent orders](../tests/snapshots/sous-top-100x30.svg)


`q`, `Esc` or `Ctrl-C` leave the screen exactly as it was; `enter` opens
the order under the cursor — its ticket, with the turn's numbers; `l` the
legend, `?` the About card, `m` turns the motion off. The vocabulary is
glossed on the screen itself (`SEAR ▐███▌ prefill`, `REHEAT 41 hit`) and
on its legend line; the numbers are the turn line's, in the terminal's own
foreground, and nothing paints over the terminal's background. It reconnects
with backoff if the daemon restarts and says so if none is running. It is
the one command in sous that imports [Textual](https://textual.textualize.io);
nothing else (the daemon included) loads it. It needs a terminal: piped or
run over a session with no pty, it prints a message on stderr and exits 2
instead of painting the pass into a pipe and waiting for a key that cannot
come.

**`sous statusline`** prints one line for Claude Code's `statusLine`
setting — `sous: decode 612 tok · 14.7 tok/s · eta 18s` during a turn,
`sous: idle · 5 slots · held` between turns, `sous: daemon down` when
nothing answers — and reads (and ignores) the JSON Claude Code pipes to it.
Add to `~/.claude/settings.json`:

```json
{"statusLine": {"type": "command", "command": "sous statusline", "refreshInterval": 1}}
```

`refreshInterval` matters: without it Claude Code re-runs the command only on
session events — a new assistant message, a compaction, a mode change — so the
line goes quiet for a whole subagent turn; with it the command runs every
second as well. The command loads none of the heavy dependencies (no
Textual, httpx or psutil); it drains stdin and fetches the status on a
thread joined to a half-second budget, printing `sous: daemon down` if that
runs out, so it costs the status bar nothing.

To bracket a subagent from the outside as well, a `SubagentStart` /
`SubagentStop` hook can append its own record — `{ts, agent_id,
agent_type}` — to a file; it sees the subagent's start and end, not the
progress-summary calls Claude Code makes in between, which only the turn
line and `sous top` show.

## The turn line

Each `/v1/messages` turn served locally logs one metadata-only line, for
example (wrapped here):

```
2026-09-10T19:26:14.025Z INFO sous.api: POST /v1/messages id=msg_… model=sous-local
  stream=1 status=200 input_tokens=84335 output_tokens=2887 stop=end_turn
  cache=hit took=turn@82647 reused_tokens=82647 prefilled_tokens=1681 forks=0 evicted=1 pressure=0
  load_s=0.0 queue_s=2.5 engine_wait_s=0.0 tokenize_s=1.1 ttft_s=9.8 prefill_s=7.9 decode_s=196.6
  prefill_tps=212.8 decode_tps=14.7 draft_rounds=1104 drafted=2208 accepted=1782 draft_context=1688
  kv8=capped kv8_rows=84671 seconds=207.4 tools=1b21cd75 system=9f8e7d6c
```

`id` is the response's message id (the same one in `message_start`, so the
line joins to Claude Code's transcript). `cache` is `hit` (this
conversation's own slot), `fork` (a copy of a shared boundary — ~45–56K
reused tokens is a tools fork, ~57K a header fork) or `miss` — `disk` when
the prefix came off disk; `took` names
the slot and its length — `turn@N` for this conversation's own slot copied
and left in place, `turn-moved@N` for one the budget could not hold a copy
of, or whose copy failed (removed and extended in place — every hit at
`prompt_cache_gb = 0`), `fork@N` for a shared boundary, `disk@N` for a
fork read off disk (`cache=disk`; the turn also republishes it as a
resident fork, so its line reads `forks=1`), `none` on a miss, and
on a hit whose warm attempt failed and was rebuilt cold (a
`WARNING py.warnings: … retrying cold` line comes first), where
`prefilled_tokens` and the phases below describe that cold attempt.
`prefilled_tokens` is what the turn had to prefill;
`forks`/`evicted`/`pressure` are what it published and what was dropped under
it — `evicted` counts every drop — budget, pressure, or the lengths below
the slot a turn takes, which the take retires — and `pressure` is the
subset of those `evicted` the pressure valve forced (not a second, disjoint
count). `load_s` (a model load, ≈0 when resident — including one this turn
only waited out, started by another request), `queue_s` (the wait for the
endpoint lock — Claude Code's small background calls hold it too),
`engine_wait_s` (the wait for the engine's own generation lock, which the
endpoint lock in front of it normally keeps at zero — an abandoned stalled
generation is what still holds it; part of `seconds` and `ttft_s`, in no
phase below),
`tokenize_s`, `prefill_s` and `decode_s` say where the time went, as far as
the prompt cache measures it — not a strict partition of `seconds`: a turn
that starts from a copied fork slot times that copy into neither phase, so
the phases can sum to less than the total. A fork written to disk
(`persist_s`) or read from it (`restore_s`) is timed into neither phase
either — both are their own fields, so `prefill_tps` stays a prefill rate
on the turn that restores. `ttft_s` is not one more slice
alongside them: it spans from the start of generation to the first token,
overlapping `prefill_s` and however much of `decode_s` ran before that token,
so adding every field this way can just as easily run past `seconds` as fall
short of it. `prefill_tps`/`decode_tps` are that same phase attribution
expressed as a rate, not a throughput measurement — `prefill_s` also carries
fork copies and the snapshot, so a turn that publishes forks reports a lower
`prefill_tps` than its real prefill speed. `draft_rounds`, `drafted` and
`accepted` are the speculative drafter's part of that decode: how many
draft-verify rounds it ran, how many tokens it proposed over them and how
many of those the exact verify kept — each round also yields one bonus
token, in neither count, so tokens per round is `(accepted + draft_rounds)
/ draft_rounds` and the acceptance rate `accepted / drafted`.
`draft_context` is how many positions of context the drafter's first draft
ran with, at most its window (2047 on the default drafter): on the hybrid
prompt-cache path the decode call itself prefills only the generation
prompt (7 tokens on Qwen3.8), and the drafter is handed the newest window
of the hidden states of everything the turn prefilled before it, so a
warm turn whose delta since the previous one was short reads short here
too, and `7` means the drafter saw the generation prompt alone. It is
measured only while the load line says `draft_context=active` and reads 0
otherwise, whatever the drafter saw; the three counts are 0 when no
drafter ran, and when it ran no round — one token asked for, or a stop on
the first (with the prompt cache off the drafter sees the whole prompt,
and they are logged the same way). `kv8` says whether that decode's
attention read the int8 copy of the context's K/V: `off` when no copy
could be made (the load line does not say `kv_int8=active`), `idle` when
the context stayed below the floor (`kv_int8_floor=`) for the whole
decode, `served` when at least one decode or verify call read it, and
`capped` when a call started at or past the ceiling (`kv_int8_ceiling=`)
— from there every call of that decode ran on the bf16 attention tile,
whether or not earlier calls were served, as the turn above did once its
84,335-token prompt grew past a ceiling of 84,481. `kv8_rows` is how many
rows the decode quantised into the copy, counted per layer (every
full-attention layer quantises the same rows): the whole context on its first
served call, then each call's new rows, counting again the rows a
rejected draft rolled back and a later call re-quantised; 0 when nothing
was served. The first served call is the decode's own last prompt token,
so the one-time build of the copy is timed into `ttft_s` and `decode_s`.
Neither field touches prefill, the forks or the slots, which hold bf16
K/V only. `seconds` is the total, running
from the moment the turn takes the endpoint lock, so client-visible latency is
`seconds` plus `queue_s`. On a miss the line adds `lcp=` (how many leading
tokens the render shared with the closest resident slot), `lcp_region=`
(`tools` below the tools boundary — the tool array changed; `system` below
the header — the system text did; `tools-or-system` below the header when it
is the only boundary, since a tool block under the floor, or one a template
renders inside the system block, cannot be told apart from the text there;
`conversation` otherwise; `-` when the probe found no boundary at all, whether
for lack of fork budget or because nothing cleared the 4096-token floor, or
when the session held no slot to compare with, `lcp=0`) and
`bounds=[tools,header]`, the boundaries the probe verified — either one is
left out when it never cleared the 4096-token floor, so this can also read
`bounds=[57123]` (only the header boundary) or `bounds=[]` (no probe ran). `tools=` and `system=` are
8-hex-character hashes of the rendered tool array and system text: comparable
across lines, not reversible. Refused requests log the same way at `WARNING`
with `status=` and `seconds=` — but there `seconds` is measured from
request receipt, not from the endpoint lock, so it already *is*
client-visible latency, with nothing to add. A streaming turn that fails
after its SSE headers already went out logs `status=200` — the status the
client actually received — with an `error=` naming the failure; alerting on
`status=5..` alone misses these, so watch `error=` on streamed turns too.
Once a request parses, its `529`, `499` and failure lines carry `id=` too —
on a streamed failure, the id `message_start` already delivered. A client that
disconnects mid-turn does not stop the turn, and its line is still written
once the turn drains. A client that disconnects while its turn is still
queued behind another logs `status=499 error=abandoned` the same way — a
*local* 499, distinct from
the forwarder's own synthesized `499` for a client gone mid-forward
(below). A locally served `count_tokens` logs its `input_tokens`, `load_s`
(the model load it paid for), `count_s` (time inside the runner) and
`seconds` (client-visible, from request receipt — it includes any wait for
a free counting thread that `count_s` does not); the engine logs `model_load
seconds=N.N model=<model_id>` when it loads, plus `positions=engine|model` on
the VLM backend (which side supplies the rotary positions behind a warm
cache) and `verify_attention=active|unavailable|off` (whether speculative
verify runs its attention as grouped exact calls, which with the attention
tile active take only the rows that see fewer than 1,536 keys, the rest
running on the tile; with `verify_attention_probe_s=` when the load-time
exactness probe ran),
`verify_norm=active|unavailable|off` (whether the exact verifier normalises
a gated-delta layer's q and k as the plain forward does, which mlx-vlm from
0.7.9 does not on its own; `off` means no drafter loaded, and `unavailable`
that a drafter's verify rows may differ from decode's — the status
document's `verify_norm` block carries the reason) and
`draft_context=active|unavailable|off` (whether the drafter is handed the
prompt's hidden states on the prompt-cache path, with
`draft_context_window=` when it is; `off` means no drafter loaded, and
`unavailable` a drafter this cannot seed — the status document's
`draft_context` block carries the reason), and on both backends
`attention_tile=active|unavailable|off` (whether decode's and speculative
verify's attention run on the tensor-unit tile, with
`attention_tile_splits=` and `attention_tile_probe_s=` when it does; `off`
means `[model].attention_tile = false` or the mlx-lm backend, and
`unavailable` a load the tile cannot serve — the status document's
`attention_tile` block carries the reason; the log has it as one INFO line
where the tile does not apply to the Mac, the model or the drafter, and as
a `WARNING py.warnings` line where it should have run and did not), then
`projection_kernel=active|unavailable|off` (whether the target's quantized
projections for speculative verify and for every call of up to eight rows —
decode and short prefill tails — run on the small-row projection kernel, with
`projection_kernel_probe_s=` when they do; `off` means
`[model].projection_kernel = false` or the mlx-lm backend, and `unavailable`
a load the kernel cannot serve, every load whose attention tile is not
`active` included, since the kernel rides on the tile — the status document's
`projection_kernel` block carries the reason, and the log splits INFO and
`WARNING` the way it does for the tile), and on the mlx-vlm backend
`projection_kernel_drafter=active|unavailable|off` (whether the DFlash
drafter's own linears ride the kernel at six rows and more, with
`projection_kernel_drafter_probe_s=` when they do; `off` means no DFlash
drafter, the kernel switched off, or a `draft_block` of 1 to 5, whose draft
calls stay below six rows in steady state, and `unavailable` a route this
load cannot serve, which the log splits into INFO — the kernel not active, a
drafter linear it cannot take, a drafter class it was not validated with —
and `WARNING` — a validated drafter whose forward differs from the mlx-vlm
code it was validated on, a failed warm-up or probe — the same way; the
status document's `projection_kernel` block carries it as `drafter`, with
its reason; at `draft_block=0` with the default DFlash2 drafter, whose own
policy stays at five rows, an `active` route serves nothing in steady
state), then
`projection_tile=active:all|active:mlp|unavailable|off` (whether speculative
verify's projections, and the short chunk a generation prefills itself, run
on the tensor-unit tile over slab-ordered weights, and at which scope: `all`
with the attention and linear-attention projections copied, `mlp` with the
MLP alone; when active, `projection_tile_probe_s=` (the real-shape compile,
the conversion, the copy, the warm-up and the probe together),
`projection_tile_budget_gib=` (what the automatic prompt-cache budget has
left beside what was copied, `unknown` when Metal's headroom could not be
read) and either `projection_tile_copy_gb=` (GB of 10⁹ bytes) or
`projection_tile_copy=skipped`; `off` means `[model].projection_tile = false`
or the mlx-lm backend, and `unavailable` a load the tile cannot serve, every
load without an active projection kernel, attention tile, DFlash drafter or
int8 prefill included — the status document's engine block carries
`projection_tile` with `state`, `scope`, `reason` (at `mlp`, why the copy was
skipped), `copy_gb` and `probe_seconds`, and the log splits INFO and
`WARNING` the way it does for the kernel, beside one INFO `projection tile:
scope=…` line at an active load naming the copy, the budget left, the
seconds and, at `mlp`, the reason), and, whenever a drafter loaded,
`draft_block=` (the verify block the engine pinned: the configured
`speculative_block_size`, or for an unset one 8 where the projection kernel
is active, 4 where only the attention tile is and 3 elsewhere, 0 being the
drafter's own policy; the status
document's engine block carries it as `draft_block`), then
`kv_int8=active|unavailable|off` (whether decode's and speculative
verify's attention read an int8 copy of the context's K/V, built inside
each generation and dropped at its end, from `kv_int8_floor=` keys up to
`kv_int8_ceiling=`, with those two and `kv_int8_probe_s=` when it does;
the ceiling is the largest attention-tile step at which that copy still
fits beside the turn's bf16 K/V in the `[model].max_context_tokens`
reserve — about 84.5K keys at 131072 and 170K at 262144 — so the copy
never takes memory from the prompt-cache slots; `off` means
`[model].kv_int8 = false` or the mlx-lm backend, and `unavailable` a load
it cannot serve, every load whose attention tile is not `active` included,
since it rides on the tile, and a window too small to put the ceiling
above the floor — the status document's engine block carries `kv_int8`
with its state and reason, and the log splits INFO and `WARNING` the way
it does for the tile). Beyond these fields, and kv8's on the turn line, none
of these kernels logs anything per turn: in-process counters count their paths
for the tests and for harnesses that wrap the daemon. `tileattn.calls`,
`projkernel.calls` and `kv8.calls` count every path they serve — the projection
tile's verify runs as `projkernel.calls["verify_tile"]` and its module calls as
`projkernel.calls["plain_tile"]`. `int8prefill.calls` has one key,
`"int8_small"`: the calls on the slab-only MLP that only its own nine-row floor
admits (under 128 rows in the last leading dimension, nine or more in all),
which stock served before the conversion, counted once per MLP call and once per
linear called on its own; the calls int8 prefill always took, from 128 rows, are
not counted. One more line names the Anthropic tool *types* a turn dropped,
when any.
Each forwarded request logs one line too: `upstream`, method, path, the
model id when the body named one, the upstream's status, and seconds to
its headers — at `INFO` whatever the status, since that is the upstream's
verdict; a `502`/`504`/`499` the forwarder itself produced (unreachable
upstream, a timeout, a client gone) logs at `ERROR` or `WARNING` instead.
The daemon also disables uvicorn's access log, which would otherwise print
every request target — query string included — at INFO. Nothing else is
logged — not a request body, not a header value, not a query string, not a
response — at any level. Errors sous produces itself are Anthropic-shaped
(`{"type": "error", "error": {"type": ..., "message": ...}}`): an oversized
body (over 32 MiB) on `/v1/messages` is a `413 request_too_large`, a prompt
that fills the local window an `invalid_request_error` saying `prompt is
too long`, an unreachable upstream a `502 api_error`. Errors from the real
API come back exactly as it sent them.
