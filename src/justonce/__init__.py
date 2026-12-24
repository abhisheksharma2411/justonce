"""justonce — make side effects happen exactly once.

    from justonce import configure, idempotent, operation_key
    from justonce.stores import SqliteStore

    configure(SqliteStore("effects.db"))

    @idempotent(key=lambda order: operation_key("charge", order.id))
    def charge_customer(order):
        return payments.charge(order.customer, order.total)

Exactly-once *delivery* does not exist. At-least-once delivery with idempotent
processing produces exactly-once *effects*. You cannot stop the duplicate
arriving — this library makes it harmless.
"""

from .asyncio import (
    AsyncIdempotent,
    AsyncStore,
    ThreadedStore,
    async_idempotent,
    configure_async,
)
from .codecs import JsonResponseCodec, ResponseCodec
from .context import current_key
from .core import (
    DEFAULT_RETENTION_SECONDS,
    DEFAULT_TTL_SECONDS,
    Idempotent,
    OnInFlight,
    OnStoreUnavailable,
    Result,
)
from .decorators import configure, get_default, idempotent
from .errors import (
    AmbientTransactionError,
    InFlightTimeout,
    JustOnceError,
    KeyReuseError,
    KeyTooLongError,
    OperationInFlightError,
    ResponseDecodeError,
    StoreBusyError,
    StoreError,
    UnsupportedByStore,
)
from .hooks import Hooks
from .keys import fingerprint, operation_key
from .logging import LoggingHooks
from .migration import Prior
from .reconcile import Action, Outcome, Plan, ReconciliationProvider, Step
from .stores.base import Claim, Record, State, Store

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_RETENTION_SECONDS",
    "DEFAULT_TTL_SECONDS",
    "Action",
    "AmbientTransactionError",
    "AsyncIdempotent",
    "AsyncStore",
    "Claim",
    "Hooks",
    "Idempotent",
    "InFlightTimeout",
    "JsonResponseCodec",
    "JustOnceError",
    "KeyReuseError",
    "KeyTooLongError",
    "LoggingHooks",
    "OnInFlight",
    "OnStoreUnavailable",
    "OperationInFlightError",
    "Outcome",
    "Plan",
    "Prior",
    "ReconciliationProvider",
    "Record",
    "ResponseCodec",
    "ResponseDecodeError",
    "Result",
    "State",
    "Step",
    "Store",
    "StoreBusyError",
    "StoreError",
    "ThreadedStore",
    "UnsupportedByStore",
    "__version__",
    "async_idempotent",
    "configure",
    "configure_async",
    "current_key",
    "fingerprint",
    "get_default",
    "idempotent",
    "operation_key",
]
