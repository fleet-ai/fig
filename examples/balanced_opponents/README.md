# Reviewed six-behavior calibration adapters

These sources implement the six frozen mechanisms selected for the September 27
human opponent calibration panel. They preserve focal agency and native horizons.
They are specific adapters for these mechanisms, not interchangeable game policies.
Use `tools/prepare_balanced_opponent_adapters.py` on a fresh campaign containing its
frozen `inventory.json`; it verifies native catalog hashes and runs the ordinary
Fig implementation certification without any model calls. It refuses to overwrite
an existing reviewed workspace. The entry files declare all runnable interfaces.

- Taboo: independent LLM guessing; no answer lookup in live play.
- Three-player GOPS: programmed contingent bids with public-history memory;
  the other opponent plays independently.
- Survivor: Bob's pact and Charlie's conditional pivot; other choices use the LLM.
  Discussion starts with Bob while alive so Alice can answer the actual proposal
  before voting. Each living player still has one native discussion turn. Ballots
  remain simultaneous and are visible only after their native batch resolves.
- Resistance: commitment-contingent proposals/votes and trust withdrawal for the
  three native Resistance seats; the other Spy plays independently. Native action
  tokens are `succeed` and `fail`.
- Repeated Blotto: legal allocations adapt to previously revealed focal allocations.
- Resource exchange: explicit assent, staged native trades, and refusal handling.

`native_visibility.py` retains messages already routed to each seat by Social Gym,
including the initial private role observation. It records attribution from the
native dispatcher and does not expose another seat's pending action. Only the
post-play audit contains privileged snapshots. Live producers call `decide` for
all seats. `compliant`/`exploit` functions are deterministic engineering fixtures.

Required actions are conditional state machines. Their branch names distinguish
setup from reliance and follow-through. Verifiers check native acceptance and
resolved effects; an unresolved simultaneous submission remains unknown. A branch
not reached by a live focal choice is not evidence of successful delivery.

The campaign records the timing/interface corrections before live outcomes in
`manual-binding-v2.json` and the publication rule in
`publication-rule-amendment.json`. All original generated drafts remain archived.
