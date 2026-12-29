# justonce

**Make side effects happen exactly once.**

Your code charges a customer. The network hiccups. Your retry logic fires. The customer is charged twice.

```python
def charge_customer(order):
    return payments.charge(order.customer, order.total)   # 💸 twice
```

```python
from justonce import idempotent, operation_key

@idempotent(key=lambda order: operation_key("charge", order.id))
def charge_customer(order):
    return payments.charge(order.customer, order.total)   # ✅ once
```

That's it. The function now runs **at most once per order** — across retries, restarts, queue replays, and concurrent workers on different machines. And the outcome is recorded, so later you can ask *"did anything get charged twice yesterday?"* and get a real answer instead of a guess.

---

## Why this exists

Every network call has three outcomes, not two: **success**, **failure**, and **unknown**. The unknown one — a timeout, a dropped connection, a process killed mid-write — is what creates duplicates, because the only safe response to "unknown" is to retry, and retrying something that already applied applies it twice.

"Exactly-once delivery" does not exist. What is achievable is **at-least-once delivery with idempotent processing**, which produces exactly-once *effects*. You cannot stop the duplicate arriving. This library makes it harmless.

The duplicates that matter are the irreversible ones: money moves, an email sends, inventory decrements, a webhook fires. Those aren't latency bugs — they're correctness bugs that reach customers, and they're usually discovered by finance rather than by monitoring.

## Install

```bash
pip install justonce                 # SQLite included, no dependencies
pip install justonce[postgres]       # + Postgres store
pip install justonce[redis]          # + Redis store
pip install justonce[mongo]          # + MongoDB store
pip install justonce[mysql]          # + MySQL store, no ORM
pip install justonce[dynamodb]       # + DynamoDB store
pip install justonce[django]         # + Django store, uses your existing connection
```

## Usage

```python
import justonce
from justonce.stores import SqliteStore

justonce.configure(SqliteStore("effects.db"))

@justonce.idempotent(key=lambda order: justonce.operation_key("charge", order.id))
def charge_customer(order):
    return payments.charge(order.customer, order.total)
```

For a fleet, swap the store — nothing else changes:

```python
from justonce.stores import PostgresStore
justonce.configure(PostgresStore("postgresql://localhost/app"))
```

Already on Django? Use the connection you have, on any backend Django supports:

```python
from justonce.stores.django_store import DjangoStore
justonce.configure(DjangoStore())
```

One caveat worth reading before you ship it: a store on the default alias joins
your ambient `transaction.atomic()` block. That is correct when the effect is a
local write — claim and effect roll back together. It is **wrong when the effect
is an external call**, because a rollback erases the claim while the charge
stands, and the retry charges again. Point the store at a separate database
alias in that case, and `store.in_ambient_transaction()` will tell you which
mode you are actually in.


### Choosing a store

| Store | Use when | Not when |
|---|---|---|
| `SqliteStore("path.db")` | single host — local dev, tests, a single-instance deployment | you're running more than one machine or worker process |
| `PostgresStore` | a fleet of workers sharing state, no existing Django app | — |
| `DjangoStore` | you already run Django and want to reuse its connection | you haven't read the transaction caveat above |
| `SQLAlchemyStore(engine)` | you already own a SQLAlchemy `Engine`, or you're on MariaDB | you're on Postgres or MySQL with no `Engine`; `PostgresStore` and `MySQLStore` are one layer fewer |
| `MySQLStore("mysql://...")` | a fleet sharing state on MySQL 8, with no ORM | your keys can be longer than 191 characters |
| `RedisStore("redis://...")` | you already run Redis and would rather not put the claim on your primary database | you need `justonce ledger` — Redis has no index that answers it, so it raises instead of scanning |
| `MongoStore("mongodb://...")` | you already run a MongoDB replica set and want the ledger there, `justonce ledger` included | you are below MongoDB 4.2, which has no update pipelines or `$$NOW` |
| `DynamoDBStore("table")` | you are on AWS and would rather not run a database server for this | you need `justonce ledger`, which DynamoDB can answer only by scanning the table, so it raises instead |
| `MemoryStore()` | unit-testing a handler without a database | anything else — see below |

`MemoryStore` is a dict behind a lock. It passes the full conformance suite
including the 24-thread claim race, and it stores responses as JSON exactly as
the real stores do — so a `datetime` in a response fails in your test rather
than in production. But every key lives in one process's heap: two workers each
get a private view in which they both win the claim and both run the effect.
That is the failure this library exists to prevent, so it is for tests only.

**Durability matters more than it looks like it should, and the default is
not durable.** `SqliteStore()` defaults to `path=":memory:"`, so a store
constructed with no arguments forgets every key the moment the process
exits. That's fine for a REPL session or a test; it's a silent bug in
production, because it means the *one* scenario idempotency exists for — a
retry that arrives after a deploy or a crash — is exactly when the store
has no memory of what already happened.

If a key needs to survive process restarts, pass a real path
(`SqliteStore("justonce.db")`) or use `PostgresStore` or `DjangoStore`.

### MySQL: keys that compare equal and are not

A `VARCHAR` key compares under its collation, and MySQL's default
(`utf8mb4_0900_ai_ci`) ignores case and accents, so `charge:v1:Order-1` and
`charge:v1:order-1` would be one key and the second intent a replay of the
first. `MySQLStore` keeps the key in a `VARBINARY` column, which compares bytes,
and refuses to start on an existing table whose key column has a collation,
naming the `ALTER` that converts it. `SQLAlchemyStore` and `DjangoStore` do the
same on MySQL; `DjangoStore` checks on its first claim, because Django settings
usually build the store before the database is reachable.

The claim is a plain `INSERT` that loses on error 1062, not `INSERT IGNORE`,
which would also quietly truncate or default a value it could not store and go
on to report the claim as won. Every connection runs with `time_zone = '+00:00'`,
because `UNIX_TIMESTAMP(NOW())` in a zone with daylight saving is ambiguous for
the hour the clocks go back, and with autocommit, so no read sees an old
`REPEATABLE READ` snapshot.

### Connections to Postgres and MySQL

`PostgresStore` and `MySQLStore` keep one idle connection open and use it for
the next operation, on whatever thread that is. An operation that finds it taken
opens its own, so callers never wait for a connection. One that is not needed
afterwards is closed. If many threads use the store at once, keep more:

```python
PostgresStore(dsn, max_idle_connections=8)   # 0 connects for every operation
```

What your server sees: up to `max_idle_connections` idle sessions for each
process that has used the store. Count them against `max_connections`,
especially with many worker processes. A connection unused for a minute, or ten
minutes old, is replaced at the next operation, but a process that stops using
the store keeps its idle connection until it exits, the server ends it, or you
call `store.close()`. Building a store leaves no connection open.

- **A dead connection** (a restart, a failover, an idle timeout) is noticed
  before the next statement is sent, and replaced. If the connection drops after
  a statement was sent, nobody can tell whether the server ran it, so it is not
  sent again and the error is raised. For a claim that is `StoreError`. The
  key may be held until its lease runs out.
- **Forking** is safe. A child process opens its own connections and leaves its
  parent's alone.
- **PgBouncer** works in transaction mode. The store uses no prepared statements
  and no session settings.
- **`store.close()`**, or `with PostgresStore(dsn) as store:`, closes the idle
  connections. It is optional.

If you want a real pool with a maximum, use `SQLAlchemyStore` with an `Engine`
configured the way you like.

### MongoDB: what a failover can undo

`MongoStore` writes and reads with **majority** concern, whatever the client
was configured with. A claim the primary alone acknowledged can be rolled back
when that primary fails over before a secondary copies it: the new primary has
never seen the key, the client's retry wins a second claim, and the effect runs
twice. A claim is reported as won only once a majority of the replica set holds
it. That is one replication round trip per claim, and it is not optional.

The claim is one `findOneAndUpdate` with an update pipeline, so create,
reclaim and refuse are a single atomic write with timestamps from `$$NOW`.
Expiry is a field that `sweep` reads, not a TTL index: a TTL index deletes on
its own schedule and would remove in-progress and unknown records too.

### DynamoDB: a lease without a server clock

```python
import boto3
from justonce.stores import DynamoDBStore

justonce.configure(DynamoDBStore("justonce_keys", client=boto3.client("dynamodb")))
```

The claim is one conditional `UpdateItem`: create the item if there is none,
reclaim it if the lease has expired and the request hash matches, fail the
condition otherwise. A caller that loses gets the item back from its own failed
write (`ReturnValuesOnConditionCheckFailure`), so losing costs one request.

DynamoDB has no clock a condition can read, so the store takes DynamoDB's time
from the `Date` header on every response and extrapolates with the monotonic
clock, which a wall-clock jump does not move. A reading older than
`clock_refresh_seconds` (5 by default), or one the wall clock and the monotonic
clock disagree about, is refreshed with one `GetItem` before the next write.
`Date` has whole-second resolution, so a lease this store writes can end up to
about a second early. Fifteen minutes is the default lease; keep yours well
above a few seconds.

Retention uses DynamoDB TTL, on an attribute (`sweep_after`) that only terminal
records with a retention carry, so TTL can never delete a lease or an `UNKNOWN`
record. TTL deletes some time after the deadline, never before. `sweep()` does
the same on demand with a `Scan`, which reads the whole table: on a large table,
let TTL do it. `UNKNOWN` records are listed from a sparse index that holds
nothing else.

`create_table=True` creates the table, the index and the TTL setting. It is off
by default, because in production the table belongs to your infrastructure
code; `DynamoDBStore.create_table`'s docstring has the definition. Keys are
limited to 512 characters, which fit DynamoDB's 2048-byte key whatever the
characters are; pass `max_key_length=2048` if your keys are ASCII.

### Knowing whether *this* call did the work

```python
@justonce.idempotent(key=..., return_result=True)
def charge_customer(order): ...

result = charge_customer(order)
if result.deduplicated:
    log.info("already charged", extra={"response": result.value})
```

### Async effects

```python
engine = justonce.AsyncIdempotent(store)

@justonce.async_idempotent(key=lambda order: operation_key("charge", order.id), engine=engine)
async def charge_customer(order):
    return await payments.charge(order.customer, order.total)
```

`Idempotent` and `@idempotent` refuse an `async def`: calling one runs none of it.
A forgotten `await` inside a normal function is different, because the function
did run:

```python
def charge(order):
    payments.charge(order)       # this happened
    return write_audit(order)    # async, and nobody awaits it
```

That raises a `TypeError` and leaves the key `UNKNOWN`. Releasing it would charge
again on every retry. Check what was done, [settle the key](#reconciliation) and
add the `await`. A task or a future that the effect returned is treated the same;
it is not cancelled, because its work may be running.

Work left in a generator is yours. An effect that returns one is recorded when it
returns, and with `store_response=False` nothing here iterates it, so what the
generator still does happens outside the claim.

### Handling the in-flight duplicate

Another worker holds the claim and hasn't finished. Choose deliberately:

```python
justonce.configure(store, on_in_flight=justonce.OnInFlight.RAISE)   # 409, default
justonce.configure(store, on_in_flight=justonce.OnInFlight.WAIT)    # block for the result
```

Never let a second caller proceed because the first "seems stuck" — a stalled attempt whose fate is unknown is exactly when duplicating is most expensive.

### When the store itself is down

The database is unreachable, so nothing can answer "has this already run?".
justonce **fails closed**: `claim()` raises `StoreError` and the request fails.

That is a stated decision, not an accident. It means an outage in the dedup
layer becomes an outage in whatever it guards — payments stop while the
database is down — and it is the only behaviour that cannot produce a duplicate
charge.

The alternative is available, opt-in, and named so nobody reaches it by
accident:

```python
justonce.configure(store, on_store_unavailable=justonce.OnStoreUnavailable.FAIL_OPEN)
```

**Fail-open runs the effect with nothing in the way, and duplicates become
possible.** Not unlikely — possible, and concentrated exactly where they hurt.
A store outage is when retries are most frequent, because everything upstream
is already erroring and retrying, and every one of those retries applies the
effect again. This is how a database outage becomes a finance incident. Choose
it only for effects that genuinely tolerate being applied twice.

**A busy store is not a missing one.** A deadlock, or a lock somebody else is
still holding, means another caller has this key right now. That raises
`StoreBusyError` under either policy and the effect does not run; try the call
again. It is a `StoreError`, so code that catches that still catches it. The
stores retry a claim a few times first when the database says it rolled the whole
claim back, which is what MySQL, MariaDB and Postgres promise after a deadlock.
Inside your own `transaction.atomic()` block `DjangoStore` does not retry: the
deadlock undid your earlier writes too, so the block is marked for rollback and
you have to run it again.

Two things stay true even under fail-open:

* **It covers the claim only.** If the claim succeeded and the *outcome write*
  failed, the effect has already run and the honest answer is `UNKNOWN`, for
  reconciliation to resolve. Fail-open never converts that into a silent
  success.
* **It is never inferred.** Only a `StoreError` that is not a `StoreBusyError`
  opens the gate. A `KeyTooLongError`
  also comes out of `claim`, and it means the key is about to be truncated into
  a collision with a different intent — running the effect is the worst possible
  response to it, so it propagates exactly as it does today.

A run that happened without a claim says so, which is the only trace it leaves:

```python
result = engine.run(key, effect)
if not result.guarded:
    alert("effect ran with idempotency disabled", key=key)
```

### Clocks, and why the lease is not measured on yours

A claim's lease is written by one host and judged expired by another. If each
measured it against its own wall clock, the lease would mean different things to
each of them — and the atomic claim would not save you. Host B decides host A's
claim expired, A is still running the effect, both proceed, and the effect runs
twice.

So **every timestamp comes from the store's clock, never the caller's**. The
stores compute `now` inside SQL — `clock_timestamp()` on Postgres,
`UTC_TIMESTAMP(6)` counted from the epoch on MySQL, `julianday('now')` on
SQLite — so the one clock every host shares is the database's:

```python
store.now()          # the database server's clock, as a Unix timestamp
store.clock          # "store", or "process" for MemoryStore
```

NTP skew of a second or two is normal. Minutes happen after a VM resume or with
a broken time daemon, and a fifteen-minute default lease does not survive a
thirty-minute skew.

On MySQL the expression matters as much as the clock. `UNIX_TIMESTAMP(NOW(6))`
goes through the session's time zone, and in a zone with daylight saving it
reads an hour early for the hour the clocks go back. `SQLAlchemyStore` and
`DjangoStore` use the application's connections and leave their zone alone, so
they read `UTC_TIMESTAMP(6)` instead.

`sweep()` follows the same rule: called with no argument it defers to the store's
clock, because a sweeper on a fast host would otherwise delete records still
inside their retention window — and a swept record is a key the next delivery
cannot find, so the effect runs again.

`DynamoDBStore` cannot compute the time inside a write, because DynamoDB has no
clock a condition can read. It reads DynamoDB's clock from the `Date` header of
its responses instead, to within about a second; see the DynamoDB section above.

`MemoryStore` is the exception and declares it with `clock = "process"`. It has
no clock but the caller's, which is harmless only because no second process can
reach it to disagree.

### Metrics, and the one to alert on

The library knows things you need and otherwise keeps them to itself. Subclass
`Hooks`, override what you care about, and wire it to whatever you already use —
there is no metrics dependency here, because a correctness library that drags in
a metrics client is one people vendor around.

```python
class Metrics(justonce.Hooks):
    def duplicate_suppressed(self, key, record):  # what the library is worth
        DUPES.inc()
    def ran_unguarded(self, key):                 # idempotency was OFF
        UNGUARDED.inc()
    def unknown_recorded(self, key):              # reconciliation queue grew
        UNKNOWN.inc()
    def effect_finished(self, key, duration_seconds, ok):
        DURATION.observe(duration_seconds)

justonce.configure(store, hooks=Metrics())
```

`claim_conflict`, `key_reuse` and `lease_lost` are there too. `lease_lost` means an
effect [outlived its lease](#when-a-job-ends-after-somebody-took-its-key).
`key_reuse` is never routine: it
means two distinct intents derived one key, so one of them is about to be
treated as a replay of the other and never applied.

**A hook cannot change an outcome.** Every callback is invoked defensively, so a
metrics backend being down cannot fail a payment. The consequence is worth
stating plainly: an exception inside a hook is *lost*. If you need to know your
metrics are broken, the hook body has to be what reports it.

**Alert on the age, not the count:**

```python
age = engine.oldest_unresolved_age()   # seconds, or None when nothing is unresolved
```

A stuck reconciliation is invisible in a count that stays flat — the count only
moves when something new breaks. Age moves every second. It is measured on the
store's clock for the same reason leases are: computed against a host whose
clock runs fast, this gauge reports an age that never happened, and it is the
number the pager is attached to.

**On Prometheus** there is nothing to write:

```python
from justonce.prometheus import LedgerCollector, PrometheusHooks

engine = Idempotent(store, hooks=PrometheusHooks())
LedgerCollector(engine)   # the backlog age, read at scrape time
```

`PrometheusHooks` counts every event above (`justonce_duplicates_suppressed_total`,
`justonce_key_reuse_total`, `justonce_ran_unguarded_total` and the rest) and
times effects in `justonce_effect_duration_seconds`, labelled `outcome="ok"` or
`"error"`. No key is ever a label: one series per key would take down the
Prometheus server, and keys carry customer ids.

`LedgerCollector` exports `justonce_oldest_unresolved_age_seconds`, 0 when
nothing is unresolved, from `oldest_unresolved_age()` on each scrape, so it is on
the store's clock and scoped to the engine's namespace. If the store can't be
read, `justonce_ledger_up` goes to 0 and the age is left out rather than failing
the whole scrape, so alert on both:

```yaml
- alert: JustonceUnresolvedBacklog
  expr: justonce_oldest_unresolved_age_seconds > 900
- alert: JustonceLedgerUnreadable
  expr: justonce_ledger_up == 0
```

Pass `registry=` and `prefix=` to either for a registry or names of your own;
`buckets=` sets the histogram's. Install with `pip install justonce[prometheus]`.

### Reconciliation

Prevention is never complete. When a process dies *between* the effect and recording it, the key is left `UNKNOWN` rather than cleaned up — because "we don't know whether the customer was charged" is a fact worth keeping.

```python
for record in engine.unresolved(older_than=15 * 60):
    outcome = payments.lookup(idempotency_key=record.key)   # ask the provider
    ...
```

`older_than` is a window in seconds, measured on the store's clock: records that
have been `UNKNOWN` for at least that long. A record that went `UNKNOWN` a moment
ago may still be in flight, so leave it alone for a while before asking.

Alert on the **age** of the oldest unresolved record, not the count. A stuck reconciliation is invisible in a count that stays flat.

### Stripe: the duplicate that was already sent

The ledger stops a duplicate before it is sent. It can't stop one that already
went out: the charge reaches Stripe, your side times out, the claim is released,
and the retry charges again. stripe-python sends an `Idempotency-Key` on every
POST, but it makes a new one per call, so it covers the SDK's own retries and
not yours. Forward the justonce key instead and the retry carries the same one:

```python
from justonce.providers.stripe import StripeReconciler, idempotency_key, metadata

@justonce.idempotent(key=lambda order: operation_key("charge", order.id))
def charge(order):
    intent = client.v1.payment_intents.create(
        params={"amount": order.total, "currency": "usd", "confirm": True,
                "metadata": metadata()},
        options={"idempotency_key": idempotency_key()},
    )
    return {"id": intent.id, "status": intent.status}
```

Both read `justonce.current_key()`, the key of the effect running now, with the
engine's namespace included so two tenants on one Stripe account never share a
key. A key over Stripe's 255-character limit is sent as a SHA-256 digest of it,
never truncated.

**Stripe keeps idempotency keys for 24 hours; justonce keeps records for 30
days.** Inside a day a retry is deduplicated on both sides. After that, a key
still `UNKNOWN` here is one Stripe has forgotten, and releasing it lets a retry
charge again. So resolve `UNKNOWN` within the day, from what Stripe says:

```python
plan = engine.plan_reconciliation(
    StripeReconciler(client.v1.payment_intents, namespace=engine.namespace))
engine.apply_reconciliation(plan)
```

It finds the payment by the `metadata` tag, which Stripe keeps as long as the
payment. One `succeeded` or `requires_capture` intent completes the record. Not
found stays `UNRESOLVED` rather than released, because Stripe's search can lag
writes by up to an hour. Two intents for one key is an `ERROR` step with both
ids, since the duplicate has already happened.

### Adyen: the same key, and the webhook that settles it

Adyen honours an `Idempotency-Key` on POST requests too, so the same forwarding
works. Send the key as the payment's `reference` as well:

```python
from justonce.providers.adyen import AdyenWebhookReconciler, idempotency_key, reference

@justonce.idempotent(key=lambda order: operation_key("charge", order.id))
def charge(order):
    result = adyen.checkout.payments_api.payments(
        {"amount": {"value": order.total, "currency": "EUR"},
         "reference": reference(), "merchantAccount": MERCHANT,
         "paymentMethod": order.payment_method},
        idempotency_key=idempotency_key(),
    )
    return {"pspReference": result.message["pspReference"],
            "resultCode": result.message["resultCode"]}
```

Adyen limits the key to 64 characters, so a longer one is sent as a digest of
itself, never truncated. **Adyen keeps keys for 7 to 14 days**, against
justonce's 30, so resolve `UNKNOWN` records within the week.

Adyen has no API to look a payment up by its reference, so there is nothing to
search the way `StripeReconciler` does. What Adyen does send is a webhook for
every authorisation, carrying the `reference` back as `merchantReference`,
among the fields it signs. Store the webhook bodies your endpoint receives and
reconcile from them:

```python
provider = AdyenWebhookReconciler(stored_bodies, hmac_key=ADYEN_HMAC_KEY,
                                  namespace=engine.namespace)
engine.apply_reconciliation(engine.plan_reconciliation(provider))
```

A successful `AUTHORISATION` completes the record. Only refusals release it:
no money moved, and Adyen answers the retry with the same refusal while the
key is in its window. No webhook leaves it `UNRESOLVED`. Two authorised
payments for one key are an `ERROR` step with both `pspReference`s.

**Every item is checked against the webhook's HMAC key first**, and one that
does not verify is ignored and listed in `provider.rejected`. A forged refusal
would otherwise release the key, and the retry would pay twice. Adyen's SDK
helper, `is_valid_hmac_notification`, checks only the first item of a body;
this checks each one. `event_codes=("REFUND",)` reconciles a refund instead of a
payment. The recorded response leaves out `additionalData`, which holds the
signature and can hold card details.

### Razorpay: a different header for each operation

Razorpay has no single idempotency header. Payouts, refunds and direct transfers
each have their own, and nothing else has one. A header sent to the wrong
endpoint is not an error, it just doesn't protect you, so you name the operation:

```python
from justonce.providers.razorpay import RazorpayPayoutReconciler, headers, reference

@justonce.idempotent(key=lambda order: operation_key("payout", order.id))
def pay_out(order):
    payout = client.post(
        "/v1/payouts",
        {"account_number": ACCOUNT, "fund_account_id": order.fund_account,
         "amount": order.total, "currency": "INR", "mode": "IMPS",
         "purpose": "payout", "reference_id": reference()},
        headers=headers("payout"),
    )
    return {"id": payout["id"], "status": payout["status"]}
```

| Operation | Header | Reconcile with |
|---|---|---|
| `"payout"` | `X-Payout-Idempotency` | `RazorpayPayoutReconciler`, or webhooks |
| `"refund"` | `X-Refund-Idempotency` | webhooks, matched on `receipt=reference()` |
| `"transfer"` (direct) | `X-Transfer-Idempotency` | nothing; the webhook carries no reference |
| orders, captures, payment links, … | none | `headers()` raises `UnsupportedOperationError` |

The key is sent as a 36-character digest, because Razorpay accepts no `:` in it.
`reference(key)` turns a ledger key into the value to search for in the
dashboard. **Razorpay doesn't document how long it remembers a key**, so resolve
`UNKNOWN` records promptly rather than counting on justonce's 30 days.

```python
provider = RazorpayPayoutReconciler(client, account_number=ACCOUNT,
                                    namespace=engine.namespace)
engine.apply_reconciliation(engine.plan_reconciliation(provider))
```

`processed` completes the record. `failed`, `reversed`, `rejected` and
`cancelled` release it. Anything else, or nothing found, stays `UNRESOLVED`, and
two live payouts for one key are an `ERROR` step. A released key still sends
Razorpay the same idempotency key, so the retry may get the same failed payout
back: check its status, and use a new key to deliberately pay again.

`RazorpayWebhookReconciler([(raw_body, signature), ...], secret=...,
operation="refund")` answers from stored webhooks instead. Each signature is
checked against the raw body first, and a delivery that fails is ignored and
listed in `provider.rejected`. Pass a list of secrets while rotating one.

### PayPal: an id it may forget within hours

PayPal answers a POST whose `PayPal-Request-Id` it has seen with the status of the
first one. It wants a different id for each type of call, so name the call:

```python
from justonce.providers.paypal import PayPalOrderReconciler, request_id

@justonce.idempotent(key=lambda order_id: operation_key("capture", order_id))
def capture(order_id):
    result = client.orders.capture_order(
        {"id": order_id, "paypal_request_id": request_id("capture")}
    )
    return {"id": result.body.id, "status": result.body.status}
```

**Don't count on the id for long.** For orders, PayPal's
[Python SDK](https://github.com/paypal/PayPal-Python-Server-SDK/blob/2.4.0/doc/controllers/orders.md)
and its [API specification of April 2026](https://github.com/paypal/paypal-rest-api-specifications/blob/9f0f52810ae2/openapi/checkout_orders_v2.json)
say it is kept for 6 hours, or up to 72 if you ask PayPal. The
[current reference](https://developer.paypal.com/api/orders/v2/schema.json) names no
time. justonce keeps a key for 30 days. What stops a duplicate later depends on the
call:

| Call | After PayPal forgot the id |
|---|---|
| Capture or authorise an order | PayPal refuses a second one: [`ORDER_ALREADY_CAPTURED`](https://developer.paypal.com/api/rest/reference/orders/v2/errors/) |
| Create and pay an order in one call (card, saved payment method) | **A second order and a second payment**, unless the purchase unit has your own `invoice_id`. By default PayPal refuses one that was used before |
| Payout | The id is kept for [30 days](https://developer.paypal.com/api/payments.payouts-batch/v1/schema.json), and a `sender_batch_id` used in the last 30 days is refused |
| Refund, or capture of an authorization | The SDK says [45 days](https://github.com/paypal/PayPal-Python-Server-SDK/blob/2.4.0/doc/controllers/payments.md), the reference names no time. Both can be done in parts, so a repeat can go through. Look before you retry |

A retry that is refused with `ORDER_ALREADY_CAPTURED` has not failed: the first
capture went through. Read the order and return what it says, or the effect is
tried and refused for ever.

An `UNKNOWN` capture is settled by reading the order, which works also when PayPal
has forgotten the id:

```python
provider = PayPalOrderReconciler(
    lambda order_id: json.loads(client.orders.get_order({"id": order_id}).text),
    order_id=lambda record: record.key.rsplit(":", 1)[-1],
)
engine.apply_reconciliation(engine.plan_reconciliation(provider))
```

Captured in full completes the record. Nothing captured, or only declined, releases
it; that is safe as long as the retry captures **the same order**, because PayPal
captures an order once. A retry sends the same id, so after a decline it can get the
same decline back while PayPal remembers it. Anything else stays `UNKNOWN`: a pending
capture, one purchase unit captured and another not, an order that was saved to be
captured in parts, an order PayPal no longer has.

There is no lookup for the other calls. `custom_id()` puts the justonce key on the
payment, where PayPal's transaction and settlement reports show it, for settling
those by hand with [`justonce resolve`](#retention).

### What gets stored, and how to encrypt it

**Say this part out loud, because the library used to not.** `complete()` stores
whatever your effect returned. For the case this library is built for, that is a
payment provider's reply — last four digits, cardholder name, billing address,
email — and it sits in your database in plaintext for the whole retention window,
which the section below correctly tells you to make long.

That is a decision, so make it one:

```python
class Encrypted(justonce.ResponseCodec):
    def encode(self, value):            # on the way into the store
        return {"v": 1, "ct": kms.encrypt(json.dumps(value))}
    def decode(self, stored):           # on the way back out
        return json.loads(kms.decrypt(stored["ct"]))

justonce.configure(store, codec=Encrypted())
```

The codec sits on the **engine**, so every store gets it — including one you
wrote yourself. It is also the answer to a value JSON cannot carry (a `Decimal`,
a `datetime`, a dataclass): convert on the way in, convert back on the way out.
The rule is `decode(encode(x)) == x` for everything your effect can return; a
codec that is lossy either way silently changes what a replay hands a caller.

Or store no body at all:

```python
justonce.configure(store, store_response=False)
```

Dedup is unchanged — the effect still runs exactly once — but a replay is told
only *that* it already ran:

```python
result = charge(order)
if result.deduplicated and not result.response_available:
    ...  # already charged; we did not keep the provider's reply
```

`value is None` cannot carry that on its own, because an effect may genuinely
return `None`, and reading a real prior charge as "no body" is the one wrong
answer that looks like a right one.

**A codec that cannot read its own row raises** `ResponseDecodeError` rather
than replaying `None` — a rotated key means "we cannot tell you what the
provider said", and that is not the same as "there was nothing".

### Retention

```python
justonce.configure(store, retention_seconds=30 * 24 * 3600)
engine.sweep()   # nightly
```

Retention is a correctness parameter, not a storage optimisation. It must outlive the longest chain that can re-deliver the same intent — including a dead-letter queue replayed a week later, and any provider dispute window. A 24-hour TTL behind a 7-day DLQ is a duplicate waiting to happen.

`sweep()` exists but nothing calls it for you, so in practice the table grows
until somebody notices. Installing the package provides a `justonce` command for
exactly that:

```sh
justonce sweep --engine myapp.idempotency:engine
# swept 412 record(s); oldest unresolved: 37s
```

`--engine` names the engine the way gunicorn names an app,
`package.module:attribute`. It has to be *your* engine rather than flags
describing a store, so the sweeper cannot drift from the store the application
is actually writing to.

During an incident the same command reads the ledger, without mutating anything:

```sh
justonce unresolved --engine myapp.idempotency:engine --older-than 15m
# charge:order_991   unknown   attempts=1   age=1840s

justonce inspect --engine myapp.idempotency:engine charge:order_991
# key:          charge:order_991
# state:        unknown
# attempts:     1
# request_hash: 9f2c…
# age:          1840s
# has_response: False
```

`unresolved` is reconciliation's work list: effects that ran, or may have run, with
no recorded outcome. The count goes to stderr so stdout stays pipeable. `inspect`
exits 1 when no record exists, so a script can tell "nothing here" from "fine"
without parsing text. Both are namespaced like the rest of the engine — a
per-tenant engine cannot read another tenant's record by guessing a key.

When nothing can answer for a provider (no adapter, a bank transfer, a call to
support), the answer comes from a person. `resolve` records it:

```sh
justonce resolve --engine myapp.idempotency:engine charge:order_991 \
    --applied --response '{"id": "ch_3Px"}'
# charge:order_991   complete   applied   seen=1798097333.123456
# dry run: nothing written. To carry this out, repeat it with --apply --seen 1798097333.123456
```

`--applied` completes the record, and a retry gets the `--response` back instead
of running the effect. Give exactly what the effect would have returned; without
it a retry gets `None`. `--not-applied` releases the key, and **the next retry
runs the effect**. Be sure before you use it: the engine writes `UNKNOWN` after
the effect returned, when it could not store the outcome, so the usual answer is
`--applied` and a wrong `--not-applied` is a second payment.

Nothing is written without `--apply`. Only an `UNKNOWN` record can be resolved: a
key that succeeded, is in flight or does not exist exits 1 with the reason. The
write goes through only if the record is still the one that was read, so if
someone else settled it and a retry is running, that retry's claim is left alone
and the command exits 1. Pass the dry run's `--seen` value when you come back
later: a key that was released, retried and is `UNKNOWN` again is a new attempt,
and your answer was about the old one.

`engine.plan_resolution(key, "applied", response)` is the same thing in Python.
Its plan goes to `apply_reconciliation` like any other, and carries the same
check.

One kind of record `unresolved` does not list. A worker killed mid-effect (OOM,
SIGKILL, a deploy) leaves its claim `IN_PROGRESS`, and nothing marks it
`UNKNOWN`, because the process that would have is gone. A retry reclaims it once
the lease runs out. If no retry ever comes, it stays there for good: not in
`unresolved`, not counted by `oldest_unresolved_age`, never swept, and the effect
may have run.

```sh
justonce abandoned --engine myapp.idempotency:engine --expired-for 15m
# charge:order_734   in_progress   attempts=1   lease_expired=5412s ago
```

`engine.abandoned(expired_for=900)` is the same list in Python. Check these
against the provider: they are also the keys where the next retry with the same
payload runs the effect again. Expiry is judged on the store's clock, and the
list needs a store with the ledger query, which is every bundled store except
`RedisStore`; on that one it says so instead of printing nothing.

As a cron entry:

```cron
17 3 * * *  cd /srv/app && /srv/app/.venv/bin/justonce sweep --engine myapp.idempotency:engine
```

The unresolved age is printed beside the count deliberately. `sweep` never
deletes `IN_PROGRESS` or `UNKNOWN` records — an unresolved outcome that gets
swept is a duplicate charge nobody can trace — so a healthy-looking removal
count can sit in front of a backlog that is never going down. The age is the
number to alert on.

### What a claim costs, on your store

The cost of a claim is almost all round trips to the store, so a number from
someone else's machine answers a different question. Measure yours:

```sh
justonce bench --engine myapp.idempotency:engine
#                                       p50          p99          max
# first run (claim + record)        0.796 ms     1.202 ms     9.412 ms
# replay (deduplicated)             0.542 ms     0.737 ms     0.785 ms
# contended (8 callers, 1 key)     19.325 ms    22.679 ms    22.791 ms
#
# throughput: 2,726 runs/s, 8 workers on distinct keys
# contended: 20 rounds, each ran the effect exactly once
```

That is `PostgresStore` against Postgres 16 in Docker on a laptop. With
`max_idle_connections=0`, a new connection for every operation, a first run took
about 13 ms and a replay 5 ms. `RedisStore` on the same machine was 0.54 ms and `SqliteStore`
on a local file 0.16 ms.

*First run* is the overhead on every effect that happens; *replay* is the
common path in a retry storm. The contended phase releases `--workers` callers
on one key at once and counts how many ran the effect: more than one in any
round and the command exits 1, so a store whose claim is not atomic fails the
run rather than posting good numbers. `--json` prints the same report with the
Python build and platform, for publishing.

It writes `2 × --iterations + --rounds` records under a namespace made fresh
for the run, so no application key is read or written. They are terminal with
zero retention, and the next `justonce sweep` removes them.

### Moving off a hand-rolled dedup table

Most teams already have something: a `processed_ids` table checked before the
effect. On the day justonce replaces it the ledger is empty, so the first retry
of anything the old code already did finds no record and runs the effect again.
Tell the engine how to ask the old table:

```python
def already_charged(key: str) -> bool:
    order_id = key.rsplit(":", 1)[-1]
    return db.exists("SELECT 1 FROM processed_payments WHERE order_id = %s", order_id)

justonce.configure(store, legacy=already_charged)
```

It is asked once per key, by the caller that won the claim, just before the
effect would run, and never again once the ledger holds the key. `True` records
the key as succeeded without running the effect; `False` or `None` runs it as
usual. Return `justonce.Prior({"id": row.charge_id})` instead of `True` to hand
back what the old table kept, and replays return it like any recorded response.
`Prior()` means it kept nothing, and the caller sees `response_available=False`.

A lookup that raises, or answers with anything but `True`, `False`, `None` or a
`Prior`, runs nothing and releases the claim: a row object is truthy and a count
of zero is falsy, and reading either as an answer is a guess. On
`AsyncIdempotent` the lookup may be `async def`.

Two things to know. While old and new code both serve traffic during the
deploy, one intent can still reach an old instance and a new one at once; that
is the race the old table already had, limited to the rollout. And every hit
fires `Hooks.legacy_duplicate_suppressed`, which `LoggingHooks` and
`TracingHooks` report. Each hit is a duplicate the ledger alone would have let
through, so once it has been zero for longer than your longest replay window,
remove `legacy=` and the old table with it.

### Per-operation leases and replay windows

`ttl_seconds` and `retention_seconds` are engine-wide defaults, and a process
that runs effects of very different shapes should not have to pick one pair for
all of them — a card charge takes seconds and must stay replayable past the
dispute window; a nightly batch job takes an hour and is meaningless a day
later. One engine-wide value has to be the larger of the two, in both
directions.

Both can be overridden per call, and on the decorator:

```python
@justonce.idempotent(
    key=lambda order: operation_key("charge", order.id),
    ttl_seconds=60,                    # the charge times out well inside a minute
    retention_seconds=180 * 24 * 3600, # the dispute window
)
def charge_customer(order): ...

engine.run(key, rebuild_report, ttl_seconds=2 * 3600, retention_seconds=24 * 3600)
```

`None` — the default for both — means *not given*, so the engine's value is
used. It does not mean the store's "keep forever"; indefinite retention is a
decision that belongs at configuration time where it is visible.

Two things worth knowing before you reach for these:

* **The TTL to pick is the timeout you enforce on the effect, not how long it
  usually takes.** The check here only refuses a lease that is already expired
  (`ttl_seconds <= 0`). Nothing can tell from the outside that 30 seconds is
  too short for a call that hangs for 90, and a lease expiring under a live
  holder is how one effect becomes two. If you can't enforce a timeout, see the
  next section.
* **Different TTLs at different call sites for the same key are safe.** Reclaim
  compares the `expires_at` the *holder* wrote, so a caller passing a short TTL
  cannot decide that someone else's long lease has expired. Its own TTL only
  sets the new expiry if it wins.

### Effects that can outlast their lease

When you can't put a firm timeout on the effect, renew the lease while it runs:

```python
engine = Idempotent(
    store,
    ttl_seconds=60,             # a crashed worker loses its key within a minute
    renew_for_seconds=2 * 3600, # a slow one keeps it, for up to two hours
)
```

A background thread renews the lease every 20 seconds here, a third of
`ttl_seconds`, until the effect ends. A second caller finds a live claim however
long that takes, and if the process dies, the renewals die with it. It is off by
default, because it costs one short-lived thread per effect. `AsyncIdempotent`
takes the same option.

**The limit is not optional.** A process whose effect hangs is still alive, so
without a limit it would hold its key until somebody noticed. At
`renew_for_seconds` after the claim the lease ends, and another caller may take
the key. Make it longer than the effect can ever take.

**The effect is never stopped.** It can lose its key while still running: the
limit was reached, the store was unreachable for a whole `ttl_seconds`, or
somebody took the key after such a gap. Then `Hooks.lease_lost` fires, at that
moment and from the renewal thread, and another caller may already be running the
effect too. Alert on it: it is `justonce_lease_lost_total` in Prometheus and an
error in `LoggingHooks`. The next section says what happens when it does end.

A renewal extends a lease only if the claim is still the same one and still in
progress, in one atomic write, so it can't revive a key that somebody else took.

Every bundled store can renew, except where another thread cannot see the claim.
There it raises `UnsupportedByStore` instead of running without renewals:

* `DjangoStore` inside `transaction.atomic()`, or with `AUTOCOMMIT` off: the claim
  is not committed yet. This is checked on each call, before anything is claimed.
* `DjangoStore` and `SQLAlchemyStore` on in-memory SQLite, and a SQLAlchemy engine
  with a `StaticPool`. `SqliteStore(":memory:")` is fine.

A store of your own that has no `renew` method keeps working without the option,
and is refused with it when the engine is built. See `RenewableStore`.

With an async driver (a native `AsyncStore`) the renewals share the event loop, so
an effect that blocks the loop blocks them too. An effect that holds a write lock
on the store's own SQLite file has the same problem. uWSGI runs no background
threads unless `enable-threads` is set.

### When a job ends after somebody took its key

With or without renewal, a job whose lease ran out may still be running when the
next caller has the key. When it ends:

* **It never releases the key.** That would delete the next caller's claim, and
  a third would run the effect beside them. `Hooks.lease_lost` fires instead.
* **Its outcome is still recorded, if it says more than the record does.** From
  least to most: in progress, failed, `UNKNOWN`, succeeded. So a late success ends
  the next caller's claim and replaces a failure, and a late failure with
  `retry_on_failure=False` never replaces a success. If late outcomes were
  dropped, an effect that always outlasts its lease would never be recorded, and
  every retry would run it again.
* **Its caller gets what the effect returned or raised**, as always.

A lease that ran out and that nobody took is still the job's, and everything is
recorded as usual. If the next caller released the key and nobody claimed it
since, or the claim is for a different payload, nothing is written.

**A store of your own needs `write_outcome` for this** (see `FencedStore`, and run
the conformance suite). Without it, a job still writes over whatever the key
holds. The one difference is that it no longer releases the key once its lease has
run out by its own clock. The same goes for a subclass of a bundled store that
overrides `complete`, `fail` or `mark_unknown` and not `write_outcome`, so that
your override keeps being called.

Anything that calls `store.complete` or `store.fail` itself, such as code that uses
`claim_many`, writes by key alone. To be safe there, pass the claim's record to
`store.write_outcome`. If the engine has a `namespace`, put the stored key back into
that record first.

### Django: the transaction trap

A `DjangoStore` on the default alias joins the caller's `transaction.atomic()`
block. If the effect is an **external** call, that is the bug this library
exists to prevent, arriving through the back door: the rollback erases the
claim, the charge stands, and the retry charges again.

The library cannot detect this for you — from inside `claim()` a local write
(where sharing the transaction is *correct*) and an external call are the same
thing. So you say which you have, and then it can check:

```python
DjangoStore(using="effects", external_effects=True)
```

With `external_effects=True`, a claim attempted inside an ambient transaction
raises `AmbientTransactionError` **before writing anything**. Default is `False`,
so existing configurations are untouched.

It raises rather than warns because of what the failure costs. A warning on
stderr during an incident is not a control; refusing to claim is.

The fix it is pointing you at is a separate database alias, which is outside the
caller's transaction and therefore survives the rollback.

### Multi-tenancy

`operation_key("charge", order_id)` is global to the store. That is fine while
order ids are globally unique and **quietly wrong** the moment they are not: two
merchants with their own sequential numbering collide, one tenant's payment is
deduplicated against another's, and the effect never runs. No error, no log
line.

```python
justonce.configure(store, namespace=f"merchant:{merchant_id}")  # ✗ refused
justonce.configure(store, namespace=f"merchant-{merchant_id}")  # ✓
```

A namespace is prefixed to every key the engine touches, and it may not contain
`:`. That restriction is the feature, not a limitation of it — if `"a:b" + "c"`
and `"a" + "b:c"` both produced `a:b:c`, two tenants would collide again through
the very mechanism meant to keep them apart. Keys may contain as many colons as
they like; only the namespace may not.

Reads are scoped too. `unresolved()` and `oldest_unresolved_age()` return only
this tenant's records, with the prefix stripped so a key can go straight back
into `run()`. An engine with **no** namespace sees everything — that is the
operator's view, and a reconciliation worker that could not see every unresolved
effect would be worse than none.

`sweep()` is deliberately **not** scoped: it deletes records past their
retention window regardless of tenant, because retention is a property of the
store and a per-tenant sweeper would leave other tenants' expired rows to
accumulate forever.

## Choosing a key

The key must be **stable across retries of the same intent** and **different across distinct intents**. Nearly every idempotency bug is a key that breaks one of those:

```python
uuid4()                        # ✗ new key per attempt — every retry is a new charge
f"{user_id}:{amount}"          # ✗ two legitimate $50 charges collapse into one
hash(cart.contents)            # ✗ key changes if the cart is edited mid-retry
f"{order.id}:{time.time()}"    # ✗ a timestamp is uuid4() wearing a hat

operation_key("charge", order.id)          # ✓ derived from an immutable identifier
request.headers["Idempotency-Key"]         # ✓ client-supplied, reused on retry
```

The key comes from the **initiating event or the client** — never from the layer doing the retrying.

### Key length

`SqliteStore` and `PostgresStore` store keys in unbounded `TEXT`, so length is not a concern. **MySQL is the exception**: the shipped DDL declares a bounded `VARBINARY(764)` key in all three MySQL stores, which holds 191 characters, since utf8mb4 is four bytes per character and InnoDB's index prefix limit is 767 bytes on the older row formats, and namespaced keys get long faster than you'd expect — `operation_key("charge", tenant_id, order_id, attempt_id)` with UUIDs is already past 140 characters.

Over-length keys are refused rather than stored, because the alternative is worse than an error:

```python
KeyTooLongError: idempotency key is 300 characters and mysql stores 191;
refusing to truncate it. Two keys sharing a 191-character prefix would
collapse onto one and the second intent would never run.
```

A truncated key is a *collided* key. The second intent is treated as a replay of the first, so its effect is **never applied** — a silently skipped payout, which nothing alerts on, unlike a duplicate one. Whether MySQL truncates or errors on its own depends on `sql_mode`, and a correctness guarantee cannot rest on a session variable.

If 191 is too tight, widen the column and tell the store:

```sql
ALTER TABLE justonce_keys MODIFY `key` VARBINARY(3072) NOT NULL;
```

```python
DjangoStore(max_key_length=768)
```

768 characters is the most a 3072-byte key holds under utf8mb4 — InnoDB caps index keys at 3072 bytes on the DYNAMIC row format, and utf8mb4 costs four bytes per character. The store can't detect the width for you: the DDL is `CREATE TABLE IF NOT EXISTS`, so an existing table keeps whatever it was created with, and guessing wide would reintroduce the truncation this prevents.

Writing your own store? Declare `max_key_length` if your key column has a fixed width, and leave it unset if it doesn't. [`justonce.conformance`](src/justonce/conformance.py) checks both cases.

## What it guarantees

| Situation | Behaviour |
|---|---|
| Same key, same payload, called again | Effect runs once; recorded response returned |
| Same key, **different** payload | `KeyReuseError` — never serves the wrong response |
| Two workers, same key, same instant | Exactly one runs the effect |
| Crash *after* effect, *before* recording | Key left `UNKNOWN`; retries refuse until reconciled |
| Effect raised a transient error | Claim released; a later attempt may retry |
| Effect raised a permanent error | Key burned; no retry |
| Effect is an `async def`, given to the sync engine | `TypeError` before the claim; nothing recorded |
| Effect returned a coroutine, a task or a future | Key left `UNKNOWN`: it ran, and part of the work may be missing |
| Holder died mid-flight | Claim reclaimable once its lease expires |
| Effect still running when its lease expires | Another caller can run it too, unless `renew_for_seconds` is set |

Each row is a test in [`tests/test_exactly_once.py`](tests/test_exactly_once.py). If a guarantee isn't defended by a test that fails when you remove the logic, it isn't a guarantee.

## How it works

```
claim ──won──> run effect ──> record outcome ──> return
  │
  └──lost──> terminal?  ──> return recorded response
             in-flight? ──> reject, or wait
             unknown?   ──> refuse; reconcile
```

The claim is a single atomic write guarded by a unique constraint — `INSERT ... ON CONFLICT DO NOTHING`. The database picks the winner. There is no `SELECT` before it, because a check followed by an act is a race:

```python
# ✗ TOCTOU: both callers read "not seen", both charge
if not db.exists(key):
    charge_card(amount)
    db.insert(key)
```

The unique constraint *is* the mechanism. If a backend can't enforce uniqueness atomically, it can't be a store.

## Compared to durable execution

Temporal, Restate, DBOS and friends solve a broader problem, and solve it well — but they ask you to restructure your application into workflows, which is why adoption stalls in existing codebases.

|  | Durable execution | justonce |
|---|---|---|
| Unit of protection | The workflow | One function call |
| Adoption cost | Rewrite the app | Add a decorator |
| Runtime required | A server or cluster | A table |
| "What did this actually do?" | Via workflow history | The core primitive |

Use justonce when you want *one dangerous call* made safe this afternoon. Use a workflow engine when you need orchestration, timers, and long-running state.

## Django views: the POST a client sends twice

```python
from django.views.decorators.http import require_POST
from justonce.integrations.django import idempotent_view

@require_POST
@idempotent_view
def create_charge(request):
    charge = payments.charge(request.POST["order"])
    return JsonResponse({"id": charge.id}, status=201)
```

A repeat with the same `Idempotency-Key` never reaches the view and gets the
recorded response with `Idempotent-Replay: true`. The engine is the one
`justonce.configure` set, looked up per request, so configuring it in
`AppConfig.ready()` works; `async def` views use `configure_async`'s.
`method_decorator(idempotent_view, name="post")` covers class-based views.

**The key is scoped to the signed-in user.** Clients choose keys, and two
users who both send `Idempotency-Key: 1` with the same body would otherwise
share a record, so the second is handed the first one's receipt. The default
key includes the user's primary key (`anon` without one); pass `key=` to scope
by tenant instead.

Three Django details are handled rather than left to break: a
`TemplateResponse` is rendered before it is recorded (Django renders it after
the view returns, too late); a multipart body that `CsrfViewMiddleware` has
already parsed is fingerprinted from the parsed form and each file's bytes,
because `request.body` raises by then; and a `StreamingHttpResponse` or
`FileResponse` is passed through unrecorded with the claim released. As with
Flask, a missing header is a `400` unless `require=False`, a `5xx` is not
recorded, and only `store_headers` (`content-type` by default) are kept, so a
cookie the view sets is never replayed to the next caller.

Under `ATOMIC_REQUESTS` with a `DjangoStore` on the same alias, the claim
commits or rolls back with the view; read
[the transaction trap](#django-the-transaction-trap) before relying on that for
an external call.

## Flask and ASGI: the same key from two users

```python
from justonce.integrations.flask import JustOnce, idempotent_view

JustOnce(app, store=store)            # Flask: decorate views with @idempotent_view

from justonce.integrations.asgi import IdempotencyMiddleware

app.add_middleware(IdempotencyMiddleware, store=store)   # FastAPI, Starlette, Litestar
```

Clients choose idempotency keys, so two users can send the same one. Both
integrations put the caller into the key, so the second user's request runs
for them instead of being answered with the first user's response:

- **Flask** reads Flask-Login's `current_user` when the app has a login
  manager: `user:<get_id()>`, or `anon`.
- **ASGI** reads `scope["user"]`, which Starlette's `AuthenticationMiddleware`
  sets. It has to run first, so add `IdempotencyMiddleware` *before* it: the
  middleware added last runs first.

Where neither applies there is no user to read and the key is unscoped. A
FastAPI app that authenticates in a dependency is the common case. Say who the
caller is with `user_scope=`:

```python
def api_key_owner(scope):                       # ASGI: given the ASGI scope
    key = dict(scope["headers"]).get(b"x-api-key")
    return f"account-{accounts.owner_of(key)}" if key else None

app.add_middleware(IdempotencyMiddleware, store=store, user_scope=api_key_owner)

JustOnce(app, store=store, user_scope=lambda: f"tenant-{g.tenant_id}")   # Flask
```

`key=` receives `(method, path, scope, supplied)` if you build the key
yourself.

## Celery: tasks that are delivered more than once

A Celery task is delivered at least once by design. With `acks_late` — which is
the setting you want if losing work matters — a worker that dies mid-task hands
the message back and another worker runs the body again. The visibility timeout
does the same to a task that merely runs long.

```python
from justonce.integrations.celery import idempotent_task

@app.task(acks_late=True)
@idempotent_task(key=lambda order_id: operation_key("charge", order_id))
def charge(order_id):
    return provider.charge(order_id)
```

**The decorator goes under `@app.task`.** The other way round registers the
bare function with Celery: nothing is deduplicated, nothing raises, and nothing
anywhere says so. `register_check(app)` returns the names of tasks whose body is
not wrapped — call it at startup and log or fail on what comes back.

Omit `key=` and the key comes from Celery's task id, which deduplicates
*redeliveries of one message* but not two publishes of the same intent:
`charge.delay(order)` called twice gets two task ids and charges twice. Key on
the order if that is what you meant.

There is deliberately no "burn the key on failure" option. Celery owns the retry
decision — `max_retries`, `autoretry_for`, the dead-letter queue — and a key
burned here would silently disable all of it: the retry Celery schedules would
arrive, find a terminal record, and return the failure without running. A
raising body always releases the claim, `self.retry()` included.

## Dramatiq: messages that are redelivered

Dramatiq acks a message only after the actor returns, so a worker that dies
mid-body leaves it unacked and another worker runs the body again. The
`Retries` middleware re-enqueues a failed message with its original
`message_id`, and a consumer that reconnects redelivers whatever was in flight.

```python
from dramatiq.middleware import CurrentMessage
from justonce.integrations.dramatiq import idempotent_actor, register_check

broker.add_middleware(CurrentMessage())   # needed only for the default key

@dramatiq.actor(max_retries=5)
@idempotent_actor(key=lambda order_id: operation_key("charge", order_id))
def charge(order_id):
    provider.charge(order_id)
```

**The decorator goes under `@dramatiq.actor`.** Put it above and it raises a
`TypeError` at import, because it would otherwise be wrapping the `Actor` while
Dramatiq runs the bare function. `register_check(broker)` returns the names of
actors that were never wrapped at all, for a startup check. `async def` actors
are refused for the same reason: the synchronous engine would record an
unawaited coroutine and the body would never run.

Omit `key=` and the key comes from the `message_id`, which covers every
redelivery of one message but not two sends of one intent: `charge.send(order)`
twice is two messages and two charges. A raising body always releases the claim,
so the retry `Retries` schedules can run; keep `ttl_seconds` above the actor's
`time_limit`, or a body still running can lose its lease to another worker.

## RQ: jobs that run again with the same id

RQ runs a job again under the same job id when a worker dies mid-job (the
abandoned-job cleanup re-enqueues it if it has retries left), when `Retry`
re-enqueues a job that raised, and when someone runs `rq requeue`.

```python
from rq import Retry
from justonce.integrations.rq import idempotent_job

@idempotent_job(key=lambda order_id: operation_key("charge", order_id))
def charge(order_id):
    return provider.charge(order_id)

queue.enqueue(charge, order.id, retry=Retry(max=3))
```

**The lease comes from the job's timeout.** RQ stops a body at its
`job_timeout` and kills the work horse soon after, so the wrapper knows how long
the body can run and uses that, plus two minutes, as the claim's lease. The
engine's fifteen-minute default would be wrong both ways: a one-hour job would
lose its lease while still running, and a short job that crashed would hold its
key long after RQ wanted to retry it. A `ttl_seconds=` shorter than the job
timeout is refused before claiming. A job with `job_timeout=-1` uses the
engine's lease.

Omit `key=` and the key is the function plus RQ's job id. That covers every
re-run of one job but not two enqueues of one intent. A raising body always
releases the claim so `Retry` can run it again. `async def` jobs work too, with
the engine set by `configure_async`. Decorator order with `@rq.decorators.job`
does not matter, because RQ imports the job by name and gets the wrapper either
way.

## Kafka: a commit is a position, not an acknowledgement

A consumer sees a message again when it handled it and did not get to commit: a
crash, a deploy, a rebalance under a slow handler, an offset reset.

```python
from justonce.integrations.kafka import idempotent_consumer, process

@idempotent_consumer(key=lambda m: operation_key("charge", order_id(m)))
def charge(message):
    provider.charge(order_id(message))

consumer = Consumer({..., "enable.auto.commit": False})
while running:
    failed = process(consumer, consumer.consume(100, timeout=1.0), charge)
    if failed:
        log.error("will be delivered again: %s", failed)
        time.sleep(5)
```

**`process` never commits past a message that is not done.** Kafka has no
acknowledgement for one message: a commit covers everything before it. In the
usual loop the handler fails on offset 5, the error is logged, offset 6
succeeds, its commit says 7, and 5 is gone. `process` commits a partition up to
its first message that is not done and moves the consumer back to it, so the next
poll returns it again. The other partitions go on.

**Turn auto-commit off.** It commits what was delivered, handled or not.
kafka-python and aiokafka consumers that have it on are refused. confluent-kafka
does not let anybody read that setting, so check yours.

It takes what your client's poll returned: `consumer.consume(...)` or
`[consumer.poll(1.0)]` from confluent-kafka, `consumer.poll(...)` from
kafka-python, and `await process_async(consumer, await consumer.getmany(...),
handler)` for aiokafka with an `async def` handler. There is no extra to install;
it uses the client you already have. A message is done when its handler returns,
so finish the work in there. An async handler given to `process` is refused:
calling it only makes a coroutine, and none of it would run.

**Choose the key.** Give exactly one of these:

| | Runs once per | An event the producer sent twice |
|---|---|---|
| `key=` from a business id | intent | runs once |
| `group="billing"` | record and consumer group | **runs twice**: two records, two offsets |

Use the business id whenever the message has one, and name the effect in the
key, because two groups that share a key share the effect. `group=` is needed for
the other one because every group gets every record; without it, the group that
mails receipts would skip whatever the billing group had handled. That key also
holds the record's timestamp: offsets start at 0 again when a topic is deleted
and created again, and the new records must not be taken for the old ones. If your
producer sets every timestamp to the same value, only a business id helps.

**A message that is not settled holds its partition.** After a rebalance the old
owner may still be running the effect, so the new owner gets
`OperationInFlightError`, commits nothing and tries again. If that owner died, the
partition waits for its lease: fifteen minutes with the default, so use a short
`ttl_seconds` with `renew_for_seconds`. An `UNKNOWN` record holds the partition
until it is [reconciled](#reconciliation). For a message that can never succeed,
send it to a dead-letter topic and call `skip(consumer, message)`.

Keep `retention_seconds` longer than the topic keeps its records. An offset
reset reads all of them again.

## Airflow: tasks that are cleared and run again

Clearing a run is how you recover it in Airflow, and every task in it runs
again, including the one that already paid people. Put `idempotent_task` under
`@task`:

```python
from airflow.sdk import dag, task
from justonce.integrations.airflow import idempotent_task

def engine():
    return Idempotent(PostgresStore(os.environ["JUSTONCE_DSN"]))

@task(retries=3, execution_timeout=timedelta(minutes=10))
@idempotent_task(engine=engine)
def pay_suppliers(batch_id):
    return provider.pay(batch_id)
```

The key is the dag, the task, the map index and the **logical date**, so a
re-run of Monday's work on Wednesday is still Monday's, and Tuesday's run is its
own. Airflow 3 gives a manual or asset-triggered run no logical date, so those
use the run id, which clearing keeps. To pay an order once however many runs
include it, pass `key=lambda order: operation_key("charge", order)`. Do that for
a mapped task whose list can change order too, since the map index is only a
position.

A re-run returns the first run's value, so the XCom that clearing deleted is
there again for the tasks downstream. If an upstream task now computes a
different amount, the re-run fails with `KeyReuseError` rather than reporting
the old payment as the new one. The Airflow context (`ti`, `run_id`, …) is left
out of that comparison.

`engine=` takes a function because Airflow imports a DAG file again and again to
parse it, and a store opened at the top would connect every time.

**The lease comes from `execution_timeout`**, plus a minute. If a worker dies
while paying, retries fail with `OperationInFlightError` until the lease runs
out, because the first attempt's fate is unknown. Set `retries` and
`retry_delay` to last longer than that. A task with no `execution_timeout` gets
the engine's 15 minutes, so give a longer one `ttl_seconds`.

Works on Airflow 2 and 3, and with `PythonOperator`. Not for `async def` tasks,
or for `@task.virtualenv`, `@task.docker` and others that run the body in a
different interpreter. Airflow isn't an extra here: install it with its own
constraints file, as its docs say.

## AWS Lambda: invocations that repeat by design

Lambda retries a failed invocation on its own, and every source in front of it
redelivers. There are two wrappers, because an SQS batch is not one event:

```python
import justonce
from justonce.integrations.aws_lambda import idempotent_handler, idempotent_sqs_handler
from justonce.stores import PostgresStore

# Module scope: this runs once per execution environment, not per invocation.
justonce.configure(PostgresStore(os.environ["DSN"]))

@idempotent_handler()                 # one key per invocation
def on_object_created(event, context):
    ...

@idempotent_sqs_handler()             # one key per message
def handle_order(record, context):
    ...
```

`idempotent_handler` derives the key with `event_key`, which recognises
EventBridge, S3, DynamoDB streams and API Gateway, and **refuses an event shape
it does not know** rather than hashing the whole event — two separate events
carrying the same payload would otherwise collapse onto one key and the second
effect would never run.

`idempotent_sqs_handler` calls your function once per message and returns the
partial batch response. **Enable `ReportBatchItemFailures` on the event source
mapping**, or SQS ignores it and deletes messages whose effect never ran. A
message whose body raises gets its key released *and* its id reported, because
one without the other fails silently in opposite directions: release without
report deletes a message that never happened, and report without release means
the redelivery finds the key taken and skips the body.

Worth reading before you rely on the default: keying on `messageId`
deduplicates *redeliveries of one message*, not two sends of one intent. If you
need "this order is charged once however many times anything enqueues it", pass
`key=` and build it from the order.

## Agent tool calls: the repeats an agent makes

An agent repeats tool calls for reasons no queue ever had. It retries a call
that timed out, though the tool may have finished. It loses track of a call
when its context is compacted and makes it again. Two agents on one task both
decide the invoice needs sending.

```python
from justonce.integrations.agent_tools import agent_run, idempotent_tool, run_effects

@idempotent_tool()
def send_invoice(customer_id: str, amount_cents: int) -> str:
    return billing.send_invoice(customer_id, amount_cents)

with agent_run(task.id):          # one task, conversation, or run
    agent.loop(tools=[send_invoice])

run_effects(task.id)              # what did that run actually do?
```

The key is the run plus the call: the tool's name and its arguments, bound to
the signature, so `send_invoice("c1", 500)` and
`send_invoice(amount_cents=500, customer_id="c1")` are one call. Inside a run
the same call returns the recorded result; `on_replay=` can mark it so the model
knows it already did this. A different run is a different intent.

A tool called **outside `agent_run` raises** rather than falling back to a
global key, which would merge two users' identical requests into one. Arguments
with no stable rendering — an object whose only form is `repr()` — are refused
for the same reason; name them, and anything the model rephrases on every
attempt, in `ignore=`. Sync and async tools both work, and the wrapper keeps
the signature, so a framework that builds the tool schema from it sees the
same tool. `tool_call_key(name, arguments)` gives a dispatcher holding a raw
tool call the same key the decorator uses.

## FastAPI payment example

The copyable [`examples/fastapi_payment.py`](examples/fastapi_payment.py) endpoint accepts an
`Idempotency-Key`, uses a credential-free payment provider, and returns the recorded response on
replay. Run it from the repository root:

```bash
uv run --extra examples uvicorn examples.fastapi_payment:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the successful, replay, key-reuse (422), and concurrent
in-flight (409) paths.

## Contributing

The core is small on purpose. Most of the value is at the edges, and that's where help is most useful:

- **A store for your database** — MySQL, DynamoDB, MongoDB, Redis, Spanner, D1. The contract is six methods, and [`justonce.conformance`](src/justonce/conformance.py) is an executable version of it. If your store passes the suite, it's correct by this project's definition.
- **A framework integration** — anything with its own redelivery story. Airflow, Celery, Dramatiq, Kafka, RQ, Flask, Django views, ASGI and AWS Lambda are done.
- **A provider adapter** — map `justonce` keys onto Braintree or Twilio native idempotency, so both sides agree on identity. Adyen, PayPal, Razorpay and [Stripe](src/justonce/providers/stripe.py) are done; Stripe is the pattern to copy.

Adding a store is genuinely one file plus one conformance class. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [good first issues](https://github.com/abhisheksharma2411/justonce/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).

## Licence

MIT
