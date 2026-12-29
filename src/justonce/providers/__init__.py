"""Provider adapters.

Each one maps a justonce key onto a provider's own idempotency, so a retry that
reaches the provider is deduplicated there too, and answers reconciliation's
question for that provider: "did this key's effect happen?"

`justonce.providers.stripe` asks Stripe's search. `justonce.providers.adyen`
answers from Adyen's signed webhooks, since Adyen has no search to ask.
`justonce.providers.razorpay` does either, and refuses the operations Razorpay
has no idempotency for. `justonce.providers.paypal` reads the PayPal order.
"""

from __future__ import annotations

__all__: list[str] = []
