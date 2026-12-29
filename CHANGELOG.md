# Changelog

All notable changes to `justonce` are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **PayPal** (`justonce.providers.paypal`). `request_id` forwards the key as
  `PayPal-Request-Id`, with a different id for each type of call, as PayPal asks.
  `PayPalOrderReconciler` settles an `UNKNOWN` capture or authorisation by reading the
  order, also after PayPal has forgotten the id, which can be within hours.
  `custom_id` labels a payment with its key. (#20)
- **Kafka consumers** (`justonce.integrations.kafka`), for confluent-kafka,
  kafka-python and aiokafka. `idempotent_consumer` runs a message handler once per
  business id, or once per record and consumer group. `process` is the loop
  around it: it commits a partition only up to its first message that is not
  done, so a failed message is delivered again and not lost to a later commit.
  `skip` gives up on one message.

## [0.3.1] — 2026-12-28

**Upgrade if you use `AsyncIdempotent.run`, or `store_response=False` with async
code.** The first could run an effect more than once, the second could record one
that never ran. Nothing to do for the upgrade: the tables are the same. One thing can
behave differently, see Changed.

**Check your data if you used one of these.** justonce can't find the affected
effects for you: the first kind looks like any other success, and the second left no
record.

- **In 0.3.0: the sync engine with an `async def` effect and
  `store_response=False`.** The key was recorded as succeeded and the effect may
  never have run. This includes `@idempotent` and the Celery and AWS Lambda wrappers
  on an async function, and those and the RQ and Dramatiq wrappers on an object with
  an async `__call__`. `idempotent_sqs_handler` on an `async def` handler reported no
  failure, so SQS deleted the message. Look for keys that succeeded and have nothing
  at the provider. If your code awaited what the call returned, the effect did run,
  but after it was recorded.
- **In 0.3.0 and every release before it: `AsyncIdempotent.run` with an effect that is not
  async**, for example `engine.run(key, lambda: charge(order))`. **The effect may have
  run more than once.** Every call ran it, raised a `TypeError` and released the key.
  Look for duplicates at the provider wherever you saw `can't be used in 'await'
  expression`.

With the default `store_response=True`, an async effect in the sync engine left the
key `UNKNOWN` instead, although it had not run. `justonce unresolved` lists those.

### Fixed

- **An `async def` effect is refused by the sync engine** with a `TypeError`, before
  anything is claimed. `@idempotent` and the wrappers refuse it when the function is
  defined, so a mistake shows at import. Partials and objects with an async
  `__call__` are recognised too.
- **An effect that returned a coroutine, a task or a future leaves the key
  `UNKNOWN`** and raises a `TypeError` that says so. It was recorded as succeeded with
  `store_response=False`. The key is not released, because the function that returned
  it did run and may have done part of its work. Both engines do this, and Flask and
  Django views that did not finish are no longer run again.
- **`AsyncIdempotent.run` records a sync effect** like any other instead of
  releasing its key.

### Changed

- **A function with a `yield` is refused as an effect when nothing would iterate it**:
  with the default codec, where it always ended as `UNKNOWN`, and with
  `store_response=False`, where it was recorded as succeeded before its body ran. With
  `store_response=False`, code that iterated `result.value` itself worked in 0.3.0;
  return the generator from a normal function to keep that. A codec that turns the
  generator into a list still works.

## [0.3.0] — 2026-12-26

**Upgrade if any effect can outlast its lease, or if you run on more than one
host.** Two of the bugs below are in 0.2.0 on every store, and each could run an
effect twice: a job that lost its key could release the next caller's claim, and
a host with a fast clock could take a claim that was still held.

### Upgrading from 0.2.0

With `SqliteStore`, `PostgresStore`, and `DjangoStore` on SQLite or Postgres there
is nothing to do. The table is the same, 0.3.0 reads what 0.2.0 wrote, and 0.2.0
reads what 0.3.0 writes, so hosts can be upgraded one at a time. A host still on
0.2.0 still has the bugs below.

- **`DjangoStore` on MySQL: convert the table before you deploy.** 0.3.0 refuses
  the table 0.2.0 created, because it could treat two different keys as one:

  ```sql
  ALTER TABLE justonce_keys MODIFY `key` VARBINARY(764) NOT NULL;
  ```

  0.2.0 keeps claiming and replaying on the converted table, so run this first
  and deploy second. Until you deploy, `unresolved()` on 0.2.0 returns keys as
  `bytes`.

  Keys are now limited to 191 characters there, down from 255. If yours are
  longer, use `VARBINARY(3072)` in the statement above and pass
  `max_key_length=768`.

- **A store you wrote yourself needs two changes.** `sweep()` now receives
  `before=None`, which means "use your own clock". A store that compares against
  it as before may delete nothing and raise nothing: a SQL `expires_at < NULL`
  matches no row. Add `now()` as well, which `oldest_unresolved_age()` and
  `unresolved(older_than=)` read. `Store` in `justonce.stores.base` describes
  both, and `justonce.conformance` tests them.

- **`PostgresStore` keeps one connection open** in each process that uses it.
  `max_idle_connections=0` opens and closes one per operation, as before.

### Fixed

- **A job that lost its key could delete the next caller's claim.** `complete`,
  `fail` and `mark_unknown` found the record by its key alone. A job whose lease
  ran out, and whose effect then raised, released the key while the next caller
  was running, and a third caller ran the effect beside them. It also deleted a
  success that was already recorded, so the next retry ran the effect again.
  Reproduced on every bundled store, with both engines.

  An outcome is now written over the claim it belongs to, in one atomic
  statement. A job that lost its key never releases it. A late success is still
  recorded, and so is a late failure or `UNKNOWN` that says more than the record
  does. See "When a job ends after somebody took its key" in the README.

  The new hook `Hooks.lease_lost` reports it when the effect ends.

  **What may look different:** an outcome that was written although its answer got
  lost stays `SUCCEEDED` and is no longer turned into `UNKNOWN`; the call still
  raises.

  Stores opt in with one new optional method, `FencedStore.write_outcome`. Every
  bundled store has it, and the conformance suite tests it. A store without it
  keeps working. A subclass that overrides `complete`, `fail` or `mark_unknown` is
  treated as one without it, so that its override is still called.

- **Clock skew between hosts could let two of them run the same effect.** A
  claim's `expires_at` was written from the claiming host's wall clock and the
  reclaim path compared it against the reading host's. With a fifteen-minute
  lease and a host thirty minutes fast, that host considered a live claim long
  expired and reclaimed it while the original holder was still inside the
  effect. The claim is atomic, so only one row changed — but both callers
  believed they held it, which is the duplicate this library exists to prevent.
  NTP drift of a second or two is normal; minutes happen after a VM resume or
  with a broken time daemon ([#47], [#63]).

  Every timestamp now comes from the store's clock rather than the caller's,
  computed inside the statement that uses it: `clock_timestamp()` on Postgres,
  `UNIX_TIMESTAMP(NOW(6))` on MySQL, `julianday('now')` on SQLite. Postgres uses
  `clock_timestamp()` rather than `now()` deliberately — `now()` is the
  *transaction's* start time, and `DjangoStore` shares the caller's ambient
  transaction, so a claim inside a long transaction would have measured its
  lease from whenever that transaction opened.

  `sweep()` and `unresolved()` take `None` to mean the store's clock, and the
  engines now pass that through by default. A sweeper on a fast host was able to
  delete records still inside their retention window, and a swept record is a
  key the next delivery of the same request cannot find.

  Stores expose `now()` and declare `clock`. `MemoryStore` declares
  `clock = "process"`: it has no clock but the caller's, which is harmless only
  because it is single-process, and a conformance test asserts that rather than
  skipping it.

- **`DjangoStore` had the same case- and accent-insensitive key on MySQL**, and
  had never run against MySQL at all ([#41]). It now runs the conformance suite
  against MySQL 8.4 in CI, through Django's own MySQL backend and mysqlclient,
  and that reproduced the bug: `charge:v1:order-1` was treated as
  `charge:v1:Order-1`. The MySQL DDL is now `MySQLStore`'s schema exactly, with
  a `VARBINARY(764)` key and the sweep index declared in the table, so the three
  MySQL stores can share one table. A table whose key column has a collation is
  refused on the store's first claim, naming the same `ALTER`.

  The claim is now a plain `INSERT` that loses on error 1062 instead of
  `INSERT IGNORE`. With `max_key_length=None`, `INSERT IGNORE` cut an overlong
  key to the column width and claimed it, so two keys sharing a prefix became
  one; MySQL now refuses the key in its default strict mode.

  **Breaking on MySQL:** `MYSQL_KEY_LENGTH` is 191, down from 255, so a key of
  192 to 255 characters now raises `KeyTooLongError`. 191 is the width the other
  two MySQL stores use, and the only one that fits the 767-byte index limit of
  the older row formats; the old comment said 255 did, but 255 characters at
  four bytes is 1020. To keep longer keys, widen the column
  (``ALTER TABLE justonce_keys MODIFY `key` VARBINARY(3072) NOT NULL``) and pass
  `max_key_length=768`.

- **Long keys could be silently truncated on MySQL, and a truncated key is a
  collided key.** The MySQL DDL declares `key VARCHAR(255)` where Postgres and
  SQLite use unbounded `TEXT`. Depending on `sql_mode`, MySQL either errored or
  quietly kept the first 255 characters — and in the quiet case two distinct
  keys sharing a prefix collapsed onto one, so a second, genuinely different
  intent was deduplicated away and **its effect never ran**. A skipped payout
  is worse than a duplicate one, because nothing alerts on it.

  Stores now declare `max_key_length` and refuse a key they cannot hold whole,
  raising the new `KeyTooLongError` before touching the database. `SqliteStore`
  and `PostgresStore` are unbounded and unaffected; `DjangoStore` reports 191 on
  MySQL and unbounded elsewhere, and accepts `max_key_length=` for anyone who
  has widened the column. The store deliberately does not guess the width: the
  DDL is `CREATE TABLE IF NOT EXISTS`, so an existing table keeps whatever it
  was created with ([#50], [#61]).

  Hashing over-length keys was considered and rejected as a default. It would
  have changed the stored key for existing rows, so a retry arriving after the
  upgrade would have missed its record and run the effect a second time —
  causing the exact duplicate this library exists to prevent, at upgrade time.

- **On MySQL, `SQLAlchemyStore` and `DjangoStore` read the clock an hour early
  for the hour daylight saving repeats, and a lease could expire as it was
  taken.** Both computed timestamps as `UNIX_TIMESTAMP(NOW(6))`. `NOW()` is a
  local time in the session's time zone, which for both stores is whatever the
  application or the server set, and in the hour the clocks go back both
  readings of 01:30 convert to the first one. Reproduced against MySQL 8.4 with
  the session in `America/New_York` and the clock pinned with `SET timestamp`:
  a claim with a 15-minute lease taken at the second 01:59 was reclaimed by
  another worker at 02:01, so both ran the effect.

  Both stores now read `UTC_TIMESTAMP(6)`, counted from the epoch with
  `TIMESTAMPDIFF`, which has no time zone in it. The session's zone is left
  alone, since these stores share the application's connections. `MySQLStore`
  was not affected: it owns its connections and sets them to UTC.

### Changed

- **`PostgresStore` and `MySQLStore` reuse their connection.** They used to open
  and close one for every operation, two or three times per effect. Above
  roughly 500 operations a second for long enough, a host ran out of local ports,
  claims failed, and `FAIL_OPEN` ran the effects without a claim. Each store now
  keeps one idle connection for the next operation, shared by all its threads.
  `max_idle_connections` keeps more, or with 0 none, as before. It does not limit
  how many are open at once, so nothing waits for a connection.

  A dead connection is replaced before a statement is sent. After one was sent, it
  is never sent again: a claim whose answer was lost raises `StoreError`, as
  before. A connection that saw an error is closed, and a forked child never
  touches its parent's.

  **What you may notice:** one idle session on the server for each process that
  uses the store. `store.close()` or `with store:` closes it, which is optional.
  psycopg no longer prepares statements on the server for this store, so it works
  behind PgBouncer in transaction mode.

- **The sync and async engines now share one state machine.** They previously
  implemented the same decision logic twice and agreed only because they were
  written together; a fix applied to one and forgotten in the other would have
  given async callers weaker guarantees than documented, silently. The decision
  is now a pure function in `justonce.machine`, which both engines call, and a
  parity suite runs ten scenarios through both and compares the outcomes to each
  other as well as to the expected answer. No behaviour change ([#51], [#60]).

  `OnInFlight` and `Result` moved to `justonce.machine` and are re-exported from
  `justonce.core`; imports from either module, and from `justonce`, are
  unaffected.

### Added

- **`renew_for_seconds`: keep the lease alive while the effect is running.** An
  effect that outlasted its `ttl_seconds` could be started again by the next
  caller. With this option on `Idempotent` or `AsyncIdempotent`, a background
  thread renews the lease every third of `ttl_seconds`, up to the limit given, so
  `ttl_seconds` can be short and a crashed worker frees its key quickly. It is
  off by default, and nothing changes without it.

  The effect is never stopped. If it loses its key while still running, the new
  hook `Hooks.lease_lost` says so (`justonce_lease_lost_total`, an error in
  `LoggingHooks`, an event on the span in `TracingHooks`), and an effect that then
  raises no longer releases a key that may be somebody else's.

- **`RenewableStore`**: an optional store protocol, `renew`, that extends a lease
  in one atomic statement only if the claim is still the same one and still in
  progress. Every bundled store has it, and the conformance suite tests it on any
  store that does. An engine refuses `renew_for_seconds` on a store without it, on
  `DjangoStore` inside `atomic()`, and on in-memory SQLite through Django or
  SQLAlchemy.

- **`justonce resolve`: settle an `UNKNOWN` record by hand.** When no adapter
  can ask the provider, an operator who checked can record the answer.
  `--applied` completes the record, with an optional JSON `--response` that a
  retry gets back. `--not-applied` releases it, so the next retry runs the
  effect. It is a dry run unless `--apply` is passed, and refuses any record that
  is not `UNKNOWN` (exit 1). The dry run prints a `--seen` value; passing it back
  refuses an answer about an attempt that has since been retried. In Python it is
  `Idempotent.plan_resolution()`, which returns a plan for
  `apply_reconciliation()`.

- **`ResolvableStore`**: an optional store protocol, `complete_unknown` and
  `release_unknown`, that settles a record in one atomic statement only if it is
  still the `UNKNOWN` one that was read. Every bundled store has it, and the
  conformance suite tests it on any store that does.

- **Airflow integration: `justonce.integrations.airflow`** ([#16]).
  `@idempotent_task`, placed under `@task`, runs a task's body once per dag,
  task, map index and logical date, so clearing a run does not pay twice. Runs
  with no logical date, which Airflow 3 gives a manual or asset-triggered run,
  are keyed on the run id; keyed on the missing date, every one after the first
  would have been skipped.

  A re-run returns the first run's value, which restores the XCom that clearing
  deleted. The Airflow context is left out of the payload check, since `ti`
  changes on every try, and a re-run with a changed argument is refused. The
  lease comes from the task's `execution_timeout`. `engine=` accepts a function,
  so parsing the DAG file opens no connection. CI runs it on Airflow 2.11 and
  3.4.

- **Razorpay adapter: `justonce.providers.razorpay`** ([#19]). Razorpay has a
  different idempotency header for payouts, refunds and direct transfers, and
  none for anything else, so `headers(operation)` returns the right one and
  raises `UnsupportedOperationError` where Razorpay would ignore it. The key is
  sent as a 36-character digest, since Razorpay refuses the `:` in every
  justonce key; `reference()` is the same value, for a payout's `reference_id`
  or a refund's `receipt`.

  `RazorpayPayoutReconciler` resolves `UNKNOWN` payouts from the payouts API and
  `RazorpayWebhookReconciler` resolves payouts and refunds from stored webhooks,
  checking each signature against the raw body first. `processed` completes the
  record; `failed`, `reversed`, `rejected` and `cancelled` release it; anything
  else, or nothing found, leaves it. Webhooks can arrive in any order, so a
  `reversed` payout wins over `processed` whichever came first. Razorpay does
  not document how long it keeps a key, so resolve `UNKNOWN` records promptly.

- **Adyen adapter: `justonce.providers.adyen`** ([#18]). `idempotency_key()`
  forwards the running effect's key as Adyen's `Idempotency-Key`, so a retry
  after a lost response gets the first payment back instead of making a second.
  Reproduced through Adyen's Python SDK: without it, a retry after a timeout
  was a second payment. A key over Adyen's 64-character limit is sent as a
  digest, never truncated. `reference()` gives the same value for the payment's
  `reference`, which Adyen signs into its webhooks as `merchantReference`.

  Adyen has no API to find a payment by reference, so
  `AdyenWebhookReconciler` resolves `UNKNOWN` records from the webhooks your
  endpoint stored: a successful `AUTHORISATION` completes the record, only
  refusals release it, none leaves it unresolved, and two authorised
  `pspReference`s for one key is an `ERROR` step. Every item is verified
  against the webhook HMAC key first; one that does not verify is ignored and
  listed in `rejected`, since a forged refusal would release the key and the
  retry would pay twice. (Adyen's SDK helper checks only the first item of a
  body.) `event_codes=` selects other events, such as refunds. The recorded
  response leaves out `additionalData`. Adyen keeps keys for 7 to 14 days, so
  resolve `UNKNOWN` records within the week.

- **`DynamoDBStore`: the claim on DynamoDB** ([#2]), for a deployment on AWS
  with no database server to run. `pip install justonce[dynamodb]`. The claim
  is one conditional `UpdateItem`, which creates, reclaims (expired lease,
  matching request hash) or refuses in one atomic write, and a loser reads the
  record off its own failed write with `ReturnValuesOnConditionCheckFailure`,
  so losing costs one request.

  DynamoDB has no clock a condition can read, so leases are measured on
  DynamoDB's clock as read from the `Date` header of its responses, and
  extrapolated with the monotonic clock. A reading older than
  `clock_refresh_seconds` (5), or one across a wall-clock jump, is refreshed
  with a `GetItem` first. A host thirty minutes fast cannot steal a live
  lease, which the conformance suite checks. `Date` has whole-second
  resolution, so a lease can end up to about a second early.

  Retention uses DynamoDB TTL on `sweep_after`, which only terminal records
  with a retention carry, rounded up, so TTL never deletes a lease or an
  `UNKNOWN` record, or a record before its retention. `sweep()` deletes the
  same records with a `Scan` and a conditional delete per item. `unresolved()`
  reads a sparse index that holds only `UNKNOWN` records. `create_table=True`
  creates the table, index and TTL setting; it is off by default.

  Keys are limited to 512 characters (`max_key_length=`), what fits DynamoDB's
  2048-byte key whatever the characters are. Not implemented: the ledger query,
  which DynamoDB could answer only by scanning; it raises
  `UnsupportedByStore`, as on Redis. CI runs the conformance suite against
  DynamoDB Local 3.3.2.

- **Prometheus metrics: `justonce.prometheus`.** `PrometheusHooks` counts
  each `Hooks` event (`justonce_duplicates_suppressed_total`,
  `justonce_legacy_duplicates_suppressed_total`,
  `justonce_claim_conflicts_total`, `justonce_key_reuse_total`,
  `justonce_unknown_recorded_total`, `justonce_ran_unguarded_total`) and times
  effects in `justonce_effect_duration_seconds`, labelled `outcome="ok"` or
  `"error"`, with both series present from the start. No key is ever a label.
  `LedgerCollector(engine)` exports `justonce_oldest_unresolved_age_seconds`
  from `oldest_unresolved_age()` at scrape time, on the store's clock and in
  the engine's namespace, 0 when nothing is unresolved. A store that cannot be
  read sets `justonce_ledger_up` to 0 and leaves the age out instead of failing
  the scrape. `registry=`, `prefix=` and `buckets=` are configurable.
  `prometheus_client` is a new optional extra, `justonce[prometheus]`, and is
  imported only when a class is built.

- **`justonce abandoned`: claims whose holder died and nobody came back for.**
  A worker killed mid-effect leaves its record `IN_PROGRESS`, and nothing marks
  it `UNKNOWN`. A retry reclaims it once the lease runs out; when none comes, the
  record stays forever. `unresolved` lists only `UNKNOWN`,
  `oldest_unresolved_age` does not count it and `sweep` never deletes it, so an
  effect that may have run was invisible to every operator tool.
  `Idempotent.abandoned(expired_for=, limit=)` lists `IN_PROGRESS` records whose
  lease ran out more than `expired_for` seconds ago, on the store's clock, and
  the command prints them with how long ago the lease ran out. Read-only and
  namespaced. It reads through the ledger query, paging past live claims rather
  than filtering one page, and raises `UnsupportedByStore` on a store without it
  (`RedisStore`). The conformance suite gains
  `test_query_carries_the_lease_deadline`.

- **`legacy=`: moving off a hand-rolled dedup table without a window**
  ([#55]). On the day justonce replaces a `processed_ids` table the ledger is
  empty, and the first retry of anything the old code already did would run the
  effect again. Both engines now take `legacy=`, a lookup asked once per key by
  the caller that won the claim, before the effect runs. `True` records the key
  as succeeded without running it; `justonce.Prior(body)` does the same and
  keeps what the old table held, through the codec; `False` or `None` runs the
  effect. Once the ledger holds a key the lookup is never asked about it again.

  It fails closed. A lookup that raises, or returns anything other than
  `True`, `False`, `None` or a `Prior` (a truthy row, a zero count, an
  un-awaited coroutine on the sync engine), runs nothing and releases the
  claim; so does a failed write after a hit. The record carries the caller's
  request hash, so a different payload under the same key still raises
  `KeyReuseError`. Hits fire the new `Hooks.legacy_duplicate_suppressed`,
  counted apart from ledger replays and reported by `LoggingHooks` and
  `TracingHooks`; when it stays at zero past the longest replay window, the
  old table can go. `AsyncIdempotent` accepts an `async def` lookup.

- **`justonce bench`**: what a claim costs on your own store ([#54]). Point it
  at the application's engine, as `sweep` is, and it times four paths: a first
  run (claim, no-op effect, record), the deduplicated replay, `--workers`
  callers released together on one key, and throughput over distinct keys.
  p50, p99 and max per phase, nearest rank, with the Python build, platform
  and CPU count, as text or `--json`. `justonce.bench.run_bench` is the same
  thing as a function.

  The contended phase doubles as a check, and the command exits 1 when a round
  ran the effect more than once, so a store whose claim is a `SELECT` then an
  `INSERT` fails instead of reporting good numbers. Records go under a
  namespace made fresh per run, are terminal with zero retention, and the next
  `sweep` removes them; the run does not sweep itself. The engine's codec is on
  the measured path and its hooks are not.

- **`MySQLStore`**: the claim on MySQL 8 with no ORM, over PyMySQL
  ([#1], [#42]). Passes the full conformance suite, including the 24-thread
  claim race and the ledger query, against MySQL 8.4 in CI. `DjangoStore` and
  `SQLAlchemyStore` already reached MySQL; this is for an application using
  neither.

  The claim is a plain `INSERT`, and only error 1062 means "lost".
  `INSERT IGNORE` also turns a `NULL` into `''` and truncates an overlong
  value, then reports the claim as won on a row that is not what was written;
  `ON DUPLICATE KEY UPDATE` reports a duplicate as one affected row under
  `CLIENT_FOUND_ROWS`. Both were checked against MySQL 8.4. The key column is
  `VARBINARY`, as in `SQLAlchemyStore`'s MySQL schema, and the table is
  shareable between the two. Every connection runs in UTC, so
  `UNIX_TIMESTAMP(NOW(6))` is not ambiguous in the hour daylight saving
  repeats, and with autocommit, so no read comes from an old `REPEATABLE READ`
  snapshot. `autocommit`, `init_command` and `charset` cannot be overridden
  through `connect_args`.

- **`MongoStore`** — the claim on MongoDB 4.2+ ([#4]), with the ledger query.
  One `findOneAndUpdate` with an update pipeline creates, reclaims or refuses
  the claim in a single atomic write, timestamped with the server's `$$NOW`.
  Writes and reads use majority concern regardless of the client, because a
  claim acknowledged by a primary that then fails over can be rolled back and
  won a second time. Comparisons require a numeric `expires_at`, since MongoDB
  orders a missing field below every number and `sweep()` would otherwise
  delete records kept without retention.

- The conformance suite now checks that a terminal record past its retention
  window still answers a repeat until it is swept, rather than being reclaimed
  as an expired lease.

- **`justonce.integrations.django.idempotent_view`** — deduplicate a Django
  view, sync or async, by its `Idempotency-Key` header. The default key is
  scoped to the signed-in user, so two users who pick the same key never share
  a record or see each other's response. `TemplateResponse` is rendered before
  it is recorded, a multipart body already parsed by `CsrfViewMiddleware` is
  fingerprinted from the parsed form and file bytes, and streaming responses
  are passed through with the claim released.

- **`LoggingHooks`** — answer "did this key dedupe?" from the log stream rather
  than by querying the store ([#52]). It implements the existing `Hooks`
  interface instead of adding a second event path, so logs and metrics see the
  same events, and it imports nothing outside the standard library.

  Every field goes into `extra`, so a JSON formatter emits real fields and a
  plain one still prints a readable line. **Responses and payload fingerprints
  are never logged.** `duplicate_suppressed` is handed a whole `Record`, whose
  `response` holds whatever the effect returned; this reads `state`, `attempts`
  and the timestamps off it and never touches `response`. `hash_keys=True`
  additionally replaces the key with a truncated digest, for keys derived from
  an email address or a customer reference.

  A successful effect logs at `DEBUG` and a failed one at `WARNING`: one INFO
  line per charge would bury the events worth seeing.

- **`justonce.tracing.TracingHooks`** — OpenTelemetry spans for idempotency
  decisions ([#25]). A replayed call sets `justonce.deduplicated` on the span
  the request already has, so "did this request do anything?" is answerable
  from the request's own trace rather than inferred from a downstream call that
  never happened. `key_reuse` and `unknown_recorded` set the span's status to
  ERROR, because each leaves work for a human and is invisible everywhere else
  in the trace.

  The effect span is built after the fact from the duration `effect_finished`
  already carries, so `Hooks` gains no `effect_started` callback and the money
  path gains no second hook. The duration is exact rather than approximate; what
  it cannot show is an effect that never finishes, which appears as a claim with
  no span under it.

  OpenTelemetry is an optional extra (`pip install justonce[otel]`) and nothing
  imports it unless you import `justonce.tracing`. `TracingHooks` is deliberately
  *not* re-exported from the top-level package, which would load the OTel API
  for everybody.

  `Record.response` and `request_hash` are never read, so a charge or an account
  number cannot reach a trace backend; `hash_keys=True` also replaces the key,
  which duplicates still group by.

- **`IdempotencyMiddleware`** — one `Idempotency-Key` header, deduplicated for a
  whole ASGI application ([#10]):

  ```python
  from justonce.integrations.asgi import IdempotencyMiddleware
  app.add_middleware(IdempotencyMiddleware, store=SqliteStore("effects.db"))
  ```

  Plain ASGI rather than Starlette's `BaseHTTPMiddleware`, so it imports nothing
  outside the standard library and behaves the same under FastAPI, Starlette or
  a hand-written app. A replay returns the stored status and body plus
  `Idempotent-Replay: true`.

  **A 5xx is not cached.** `cacheable` defaults to `status < 500`, and a
  response that fails it releases the claim instead of recording it, so the
  client's retry runs. Caching a 500 for the retention window turns one bad
  minute into a key that can never succeed.

  Only `store_headers` — `content-type` by default — is written to the ledger
  and replayed, so a `Set-Cookie` is never handed to the next caller of that
  key. The first, non-replayed response still carries every header the handler
  set; the filter applies to the stored copy alone.

- **`justonce.integrations.flask`** — a Flask extension and a per-view
  decorator ([#13]). `JustOnce(app, store=...)` puts one engine on the
  application; `@idempotent_view` deduplicates a single route by its
  `Idempotency-Key` header. A repeat never reaches the view and comes back with
  `Idempotent-Replay: true`.

  Opt-in per view rather than a `before_request`, because an application that
  deduplicates every route is almost never what anyone wants and is hard to
  notice going wrong. For the same reason a missing header is a `400` by
  default here, where the ASGI middleware passes an unkeyed request through:
  decorating a view is an explicit statement that *this* endpoint is not safe to
  run twice. `require=False` covers the migration case.

  A `5xx` is not recorded, so the client's retry runs the view again rather than
  being answered with the same failure forever. Neither is a streamed or
  `send_file` response: reading its body would drain the iterator the client is
  about to be handed.

  Only `store_headers` are recorded and replayed; everything else is
  per-exchange. The live response is sent exactly as the view wrote it — the
  filtering applies to the ledger's copy alone, so a first response does not
  lose its `Set-Cookie`.

- **`MemoryStore`** — a dict behind a lock, for unit-testing handlers without a
  database ([#9], [#62]). Passes the full conformance suite, the 24-thread claim
  race included, because an in-memory store that is not thread-safe passes a
  user's single-threaded tests and tells them their concurrent code is fine.

  It stores responses as JSON text rather than keeping the object handed in, so
  a `datetime`, a `Decimal` or a model instance fails here exactly as it would
  against `SqliteStore` or `PostgresStore`. A double more permissive than
  production turns a green suite into a false negative. The round trip is also a
  deep copy, so mutating a response afterwards cannot retroactively change what
  was recorded.

  Process-local and non-durable by construction: two instances share nothing, so
  both callers win the claim. The docstring, the README and a test all say so.

- The conformance suite now covers key width: a long key must survive intact,
  two long keys differing in one character must not collide, and a store that
  cannot hold a key must refuse it rather than truncate. A store that truncates
  now fails the contract ([#50], [#61]).

- **`RedisStore`** ([#3]): the claim as one Lua script, with leases measured by
  Redis's own clock. Needs Redis 5.0. The ledger query is not implemented there
  and raises `UnsupportedByStore`. `pip install justonce[redis]`.

- **`SQLAlchemyStore`** ([#5]): the claim through an `Engine` you already have, on
  SQLite, Postgres or MySQL. Any other dialect is refused at construction.
  `pip install justonce[sqlalchemy]`.

- **Celery: `justonce.integrations.celery`** ([#11]). `@idempotent_task`, under
  `@app.task`, runs a body once per key. Without `key=` the key is the task id,
  which covers redeliveries of one message but not two `delay()` calls for the
  same thing. `register_check(app)` names tasks where the decorator is in the
  wrong order.

- **Dramatiq: `justonce.integrations.dramatiq`** ([#14]). `@idempotent_actor`,
  under `@dramatiq.actor`, keyed on the message id unless `key=` is given. The
  wrong decorator order raises `TypeError` at import, and `async def` actors are
  refused.

- **RQ: `justonce.integrations.rq`.** `@idempotent_job` runs a job once per job
  id, or per `key=`. The lease comes from the job's own timeout.

- **AWS Lambda and SQS: `justonce.integrations.aws_lambda`** ([#15]).
  `idempotent_handler` keys a whole invocation. `idempotent_sqs_handler` keys each
  message and returns the partial batch response, so one bad message does not
  block or skip the others.

- **Agent tool calls: `justonce.integrations.agent_tools`.** `@idempotent_tool`
  runs a tool call once per run, keyed on the run, the tool and its arguments.
  `agent_run(run_id)` sets the run, and `run_effects(run_id)` lists what it did.

- **Stripe adapter: `justonce.providers.stripe`.** Sends the running effect's key
  as Stripe's `Idempotency-Key`, so a retry after a lost response gets the first
  charge back. `StripeReconciler` resolves `UNKNOWN` records from Stripe. Stripe
  keeps keys for 24 hours, so resolve those within the day.
  `justonce.current_key()` gives any other client the same key.

- **`justonce reconcile` and `ReconciliationProvider`** ([#23]): ask the system an
  effect was applied to what happened, then complete or release the `UNKNOWN`
  record. Writes nothing without `--apply`. In Python it is
  `plan_reconciliation()` and `apply_reconciliation()`.

- **The `justonce` command**, with `sweep` for cron ([#45]), and `unresolved` and
  `inspect` for reading the ledger during an incident ([#23]). `--engine` names
  your application's own engine, as `package.module:attribute`.

- **`query()` and `summary()`** ([#27]): which keys were affected, by prefix, state
  and time window, and how many are in each state.

- **`Hooks`** ([#67]): a base class for metrics and logs, called when a duplicate is
  suppressed, a claim conflicts, an outcome is unknown, and so on. A hook that
  raises cannot change the outcome. `oldest_unresolved_age()` is the number to
  alert on.

- **`codec=` and `store_response=False`** ([#29], [#48]). What an effect returns is
  stored as plain JSON, as it was in 0.2.0. A `ResponseCodec` can encrypt it or
  handle types JSON cannot, and `store_response=False` leaves it out. A response
  that cannot be decoded raises `ResponseDecodeError`; it is never replayed as
  `None`.

- **`namespace=`** on the engine keeps one tenant's keys and reads apart from
  another's ([#68]).

- **`ttl_seconds` and `retention_seconds` on each `run()`** and on the decorators,
  in place of one pair for the whole engine ([#66]).

- **`on_store_unavailable=OnStoreUnavailable.FAIL_OPEN`** ([#64]) runs the effect
  without a claim when the store is down, and says so in `Result.guarded`.
  Duplicates are possible in that mode. The default is still to raise.

- **`claim_many()`** ([#28]) claims a batch of keys, in one statement on SQLite and
  one by one elsewhere.

- **`DjangoStore(external_effects=True)`** ([#44]) refuses to claim inside
  `atomic()`, where a rollback would erase the claim but not the charge.

### Fixed since 0.2.0, in code that 0.2.0 did not have

These bugs were only ever on `main`. They matter if you installed from git.

- **Under `FAIL_OPEN`, a database busy with a key was treated as a database that
  was down, and the effect ran beside whoever held the key.** On MySQL and
  MariaDB that needed nothing unusual: when a key is released, the `INSERT`s
  waiting on it each take a shared lock on the deleted row, each then wants an
  exclusive one, and InnoDB rolls one back as a deadlock (error 1213). That
  surfaced as `StoreError`, which `FAIL_OPEN` reads as an outage. With 12 callers
  on one key whose effect keeps failing, `MySQLStore`, `SQLAlchemyStore` and
  `DjangoStore` ran 38% to 73% of effects beside another run of the same key.

  The same happened, less often, for a MySQL lock wait timeout (1205), a Postgres
  deadlock, serialization failure or `lock_timeout` (`40P01`, `40001`, `55P03`),
  and a SQLite file locked by another process.

  These now raise `StoreBusyError`, a new subclass of `StoreError`, and
  `FAIL_OPEN` does not run the effect for it. A claim the database rolled back
  whole is retried first, up to five times with a short random wait, so most
  deadlocks are never seen. A lock timeout is not retried.

  **Changed for `FAIL_OPEN` users:** a call that used to run unguarded because the
  database was busy now raises `StoreBusyError`. An unreachable database still
  fails open. Under `FAIL_CLOSED`, the default, no duplicate was possible; the
  difference there is that a deadlocked claim is usually retried instead of
  raised. Third-party stores should raise `StoreBusyError` for contention; one
  that raises plain `StoreError` behaves as before.

  `DjangoStore` inside the caller's `atomic()` block does not retry. The deadlock
  undid the caller's earlier writes, and MySQL would let the block carry on and
  commit the rest, so the block is marked for rollback.

- **Applying a reconciliation plan could release a retry that was running.**
  `apply_reconciliation` read the record and then wrote without a condition. If
  someone else released the key and a retry claimed it in between, the write
  deleted the retry's live claim, and the next retry ran the effect beside it.
  Reproduced on Postgres, MySQL and Redis with four resolvers and eight retries:
  the effect ran more than once in 33, 12 and 25 of 100 rounds. The check and the
  write are now one atomic statement on every bundled store. The record must also
  not have been written since the plan read it, so a plan no longer settles a
  later attempt that is `UNKNOWN` again. Such records are counted in
  `Applied.stale`. If you subclass a bundled store and override `complete` or
  `fail`, override `complete_unknown` and `release_unknown` as well:
  reconciliation calls those now.

  The response in a plan also skipped the engine's `codec`, so with an
  encrypting codec it was stored in the clear and the next retry raised
  `ResponseDecodeError`; and `store_response=False` stored it anyway. Both are
  honoured now.

- **`--older-than` never matched anything.** `justonce unresolved --older-than
  15m` and `justonce reconcile --older-than 15m` always came back empty. The CLI
  and `Idempotent.unresolved` / `plan_reconciliation` pass a window in seconds
  (900), but every store reads `older_than` as a point in time, so the query
  was `updated_at <= 900`, a moment in January 1970. Reproduced: a record
  `UNKNOWN` for two seconds was not listed with `--older-than 1s`, and was with
  `time.time() - 1`. During an incident that reads as an empty reconciliation
  queue.

  The engine now converts the window once, to `store.now() - older_than`, on
  the store's clock as leases and `abandoned()` are. The store contract is
  unchanged and now documented: `Store.unresolved(older_than=)` is a point in
  time. A negative window raises `ValueError`, and so does one over twenty
  years, which is a timestamp passed where a window was meant.

  **Breaking if you passed a timestamp to the engine.** Code that called
  `engine.unresolved(older_than=time.time() - 900)` to work around this now
  gets a `ValueError`; pass `older_than=900`. Calling a store directly is
  unchanged.

  The two tests that covered this checked only that a fresh record was hidden,
  which an `--older-than` that hid everything also did; both now check that an
  old record is listed. The conformance suite gains
  `test_engine_older_than_is_a_window_measured_on_the_stores_clock` and
  `test_unresolved_older_than_is_a_cutoff_on_the_stores_clock`, so every store
  is checked through the engine as well as directly.

- **On MySQL, `SQLAlchemyStore` treated keys that differ in case or accents as
  one key.** The key column was a `VARCHAR`, so it compared under the table's
  collation, and MySQL's default (`utf8mb4_0900_ai_ci`) is case- and
  accent-insensitive. `charge:v1:Order-1` and `charge:v1:order-1` hit the same
  primary key: the second intent was replayed the first one's response, or
  refused as key reuse, and its effect never ran. Reproduced against MySQL 8.4.
  The column is now `VARBINARY(764)`, which compares bytes.

  `CREATE TABLE IF NOT EXISTS` does not change an existing table, so the store
  now refuses to start on one whose key column has a collation, naming the
  statement that converts it:
  ``ALTER TABLE justonce_keys MODIFY `key` VARBINARY(764) NOT NULL``.

  The conformance suite gains `test_keys_are_compared_exactly`, and CI now runs
  the SQLAlchemy MySQL dialect against MySQL 8.4; it was previously skipped
  everywhere.

- **The Flask and ASGI integrations scope the key to the caller**, as the
  Django one does. Clients choose idempotency keys, and two users who sent the
  same key with the same body to the same route shared one record: the second
  was handed the first one's response and their own request never ran. The
  Flask default reads Flask-Login's `current_user` when the app has a login
  manager; the ASGI default reads `scope["user"]` as Starlette's
  `AuthenticationMiddleware` sets it. Both take `user_scope=` for anything
  else (a tenant, an API key's owner), and `user_scope=None` turns scoping off.

  `key=` now receives `(method, path, scope, supplied)`. A three-argument key
  still works, is called without the scope, and raises a `DeprecationWarning`
  at construction.

  Scoped keys are spelled `http-scoped:v1:<scope>:<method>:<path>:<key>`, not
  the unscoped key with one more part, because the supplied key may contain
  `:`. Where the scope is unknown for some requests, an unscoped caller could
  otherwise send `tenant-a:1` and produce tenant a's key for `1`.

  **Upgrading:** with no user to scope by, keys are spelled as before. Apps
  using Flask-Login, or Starlette authentication inside the middleware, get new
  keys, so a retry that straddles the deploy runs once more rather than
  replaying.

## [0.2.0] — 2026-08-21

### Fixed

**If you use the SQLite or Postgres store, upgrade.** Both defects below could
let a retry produce a second effect — the failure mode this library exists to
prevent.

- **`retention_seconds` was ignored, so keys were forgotten early.** A completed
  record kept the *claim lease's* `expires_at`, and `sweep()` reads that column
  for terminal records too. A record was therefore deleted one claim-TTL after it
  was written, however long retention was configured for. Once the key is gone, a
  retry arriving inside the intended retention window is indistinguishable from a
  first attempt and executes again. `expires_at` is now replaced when a record
  becomes terminal, and a terminal record written with no retention is never
  swept ([#39], [#59]).
- **An expired lease could be reclaimed by a different payload.** The reclaim
  `UPDATE` did not compare `request_hash`, so a caller whose request differed
  from the original could inherit the key and run — precisely what an
  idempotency key exists to stop. Reclaim now requires a matching fingerprint;
  a diverging caller loses the race and meets the recorded hash ([#40], [#59]).
- **Postgres responses failed to decode depending on which store created the
  table.** `PostgresStore` declared `response` as `JSONB` while `DjangoStore`
  declared it `TEXT`, so whichever ran first won and the other's reads broke.
  The DDL is now aligned, and both stores read `response::text` so the value is
  decoded exactly once regardless of column type ([#57]).

### Added

- **`DjangoStore`** — reuses Django's existing database connection, for projects
  that already run Django. Reads `store.in_ambient_transaction()` so you can tell
  whether the store shares a transaction with your business writes.
- **Runnable FastAPI payment example** under `examples/`, exercising the retry,
  crash, divergence and concurrency paths end to end ([#38]).
- **Store selection guidance** in the README: which store to use, which not to,
  and why `SqliteStore()` with no path — the default — is not durable ([#58]).

### Changed

- `Store.complete()` and `Store.fail()` take `retention_seconds`, so retention is
  applied where the record becomes terminal rather than inferred later.
- Conformance suite additions covering retention that outlives a short claim
  lease, reclaim under a diverging fingerprint, and terminal records with no
  retention. **Two existing conformance tests were asserting the [#39] bug** —
  they swept a terminal record on its claim TTL and called it retention — and
  have been rewritten.

### Fixed (internal)

- Strict `mypy` now passes across the package.

## [0.1.0] — 2026-08-11

Initial release: the `@idempotent` decorator, `SqliteStore` and `PostgresStore`,
the claim → run → record protocol with atomic claims, divergence detection via
request fingerprint, `UNKNOWN` state and reconciliation, and the store
conformance suite.

[#9]: https://github.com/abhisheksharma2411/justonce/issues/9
[#25]: https://github.com/abhisheksharma2411/justonce/issues/25
[#13]: https://github.com/abhisheksharma2411/justonce/issues/13
[#38]: https://github.com/abhisheksharma2411/justonce/pull/38
[#39]: https://github.com/abhisheksharma2411/justonce/issues/39
[#40]: https://github.com/abhisheksharma2411/justonce/issues/40
[#57]: https://github.com/abhisheksharma2411/justonce/pull/57
[#58]: https://github.com/abhisheksharma2411/justonce/pull/58
[#59]: https://github.com/abhisheksharma2411/justonce/pull/59
[#50]: https://github.com/abhisheksharma2411/justonce/issues/50
[#51]: https://github.com/abhisheksharma2411/justonce/issues/51
[#60]: https://github.com/abhisheksharma2411/justonce/pull/60
[#61]: https://github.com/abhisheksharma2411/justonce/pull/61
[#62]: https://github.com/abhisheksharma2411/justonce/pull/62
[#47]: https://github.com/abhisheksharma2411/justonce/issues/47
[#63]: https://github.com/abhisheksharma2411/justonce/pull/63
[#10]: https://github.com/abhisheksharma2411/justonce/issues/10
[#52]: https://github.com/abhisheksharma2411/justonce/issues/52
[#1]: https://github.com/abhisheksharma2411/justonce/issues/1
[#4]: https://github.com/abhisheksharma2411/justonce/issues/4
[#41]: https://github.com/abhisheksharma2411/justonce/issues/41
[#42]: https://github.com/abhisheksharma2411/justonce/issues/42
[#54]: https://github.com/abhisheksharma2411/justonce/issues/54
[#55]: https://github.com/abhisheksharma2411/justonce/issues/55
[#2]: https://github.com/abhisheksharma2411/justonce/issues/2
[#18]: https://github.com/abhisheksharma2411/justonce/issues/18
[#19]: https://github.com/abhisheksharma2411/justonce/issues/19
[#16]: https://github.com/abhisheksharma2411/justonce/issues/16
[#3]: https://github.com/abhisheksharma2411/justonce/issues/3
[#5]: https://github.com/abhisheksharma2411/justonce/issues/5
[#11]: https://github.com/abhisheksharma2411/justonce/issues/11
[#14]: https://github.com/abhisheksharma2411/justonce/issues/14
[#15]: https://github.com/abhisheksharma2411/justonce/issues/15
[#23]: https://github.com/abhisheksharma2411/justonce/issues/23
[#27]: https://github.com/abhisheksharma2411/justonce/issues/27
[#28]: https://github.com/abhisheksharma2411/justonce/issues/28
[#29]: https://github.com/abhisheksharma2411/justonce/issues/29
[#44]: https://github.com/abhisheksharma2411/justonce/issues/44
[#45]: https://github.com/abhisheksharma2411/justonce/issues/45
[#48]: https://github.com/abhisheksharma2411/justonce/issues/48
[#64]: https://github.com/abhisheksharma2411/justonce/pull/64
[#66]: https://github.com/abhisheksharma2411/justonce/pull/66
[#67]: https://github.com/abhisheksharma2411/justonce/pull/67
[#68]: https://github.com/abhisheksharma2411/justonce/pull/68
[Unreleased]: https://github.com/abhisheksharma2411/justonce/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/abhisheksharma2411/justonce/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/abhisheksharma2411/justonce/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/abhisheksharma2411/justonce/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/abhisheksharma2411/justonce/releases/tag/v0.1.0
