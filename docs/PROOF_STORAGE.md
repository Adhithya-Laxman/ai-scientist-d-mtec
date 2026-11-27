# Shared provider evidence

Provider budget evidence is an ordered list of `{path, sha256}` records pointing
to saved provider responses. It is integrity evidence, not additional model
prompt context. Keep the original responses and every reference, including order
and repeated entries.

`storage.write_json` stores each nonempty, schema-valid `evidence` or `proofs`
list as references to immutable chunks of at most 64 entries. Chunks use the
SHA256 of canonical JSON and deterministic gzip storage under the ignored
`results/proof-objects` directory. Identical chunks are shared across files,
requests and models; different evidence remains distinct.

This covers native and named RunStore configurations, states, jobs, attempt
metadata and preflight records, plus hash-named provider-limit/admission caches
under `data/cache/provider_budgets/v2`. Empty lists remain empty; unrelated
evidence schemas and reserved diagnostic/optimizer roots remain unchanged.
Raw HTTP response bodies and request journals retain their existing format.

Always use `storage.read_json` for these checkpoints. It verifies and reconstructs
the exact logical value before budget/source-hash and fingerprint validation.
Missing or corrupt objects fail closed. `file_hash` still hashes physical bytes;
this format does not redefine historical bytepins. Continuation cache collection
includes and hashes every reachable object. Never garbage-collect the shared
store from a reference scan: an object may precede its checkpoint publication.

## Existing records

The human-authorized migration uses ignored, versioned diagnostic folders and
one-use attempts. Attempt `proof-reference-20261124-001` retained verified partial
work and stopped at an existing hardlink; it must not be replayed. Continuation
`proof-reference-20261124-002` excludes every previously visited run and skips
already-shared files before projection.
It only rewrites shrinking, unpinned native config/state/provider-plan files
larger than 32 KiB, after terminal and ownership checks. Pinned records, shared
current optimizer dependencies and unknown/nonterminal runs are retained.

Before each replacement, the migration preserves exact original-byte recovery
and fsyncs a private recovery intent. V2 archives the small reference envelope
and an indent/newline recipe only when reconstruction matches the original bytes
exactly; other formats keep raw gzip originals. Archived envelopes remain
independent of later checkpoint changes, but require their shared proof objects.
V1 raw archives remain unchanged. The migration checks repository and
root headroom, including object allocation overhead, and preserves the original
5 GiB reserve. Original preflight writers do not share the native lock: the
migration therefore requires stopped workers and checks process/container
inactivity as well as file locks and identities. These checks do not exclude an
arbitrary newly started writer.

The migration's `restore.py` accepts a native ID and independently retained
intent SHA256. It takes ownership locks, verifies the intent and original bytes,
checks both filesystems' reserve and refuses evolved/conflicting checkpoints.
Do not rerun the migration attempt or old consumed offload/restore jobs. Keep
all originals, recovery records and shared objects.

The migration summary separates source allocation removed, new shared objects
and retained original archives. Directory/receipt overhead is separate; a `df`
change alone is not measured reclamation. Small, nonshrinking and protected
legacy records are exceptions, not evidence of complete reference-only migration.

## Frozen workers

Working-code tests do not deploy a frozen worker. Readers predating the proof
codec require exact original-byte restoration or a separately verified compatible
continuation. The offline coaching candidate copies the original runtime and
changes only storage hooks, the proof codec and reachable-object collection.
The old provider-batching performance gate does not authorize these storage
changes. Preserve that gate and establish a new guarded compatible continuation
before execution; never hot-edit frozen code or bypass identity/allowance checks.
