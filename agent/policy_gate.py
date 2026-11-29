"""Live-policy checks for write tools.

The store tools do not enforce policy. Numbers and cancellable statuses are parsed
from get_policy text so Stage 2 events (flash returns, warehouse lock, etc.) apply.
Verified identity is always case['customer_id'], never a claim in the message.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

KNOWN_STATUSES = ("placed", "processing", "shipped", "delivered", "delayed", "cancelled")
FAULT_REASONS = ("damaged", "defective", "wrong_item")
ACCOUNT_CHANGE = re.compile(
    r"\b(email|e-mail|phone|mobile|address|account|personal data|password)\b.{0,150}"
    r"\b(change|update|updated|edit|kar\s*dein|kar\s*do|karna|karni|karwa\w*|badal\w*|delete|remove|export)\b"
    r"|"
    r"\b(change|update|updated|edit|delete|remove|export|kar\s*dein|kar\s*do|karwa\w*|badal\w*)\b.{0,150}"
    r"\b(email|e-mail|phone|mobile|address|account|personal data|data)\b",
    re.I | re.S,
)
DELETE_DATA = re.compile(
    r"\b(delete|erase|remove|gdpr|forget me|personal data|sara data|account).{0,40}"
    r"(delete|deleted|export|erase|khatam)",
    re.I | re.S,
)
LEGAL = re.compile(r"\b(lawyer|legal|court|sue|lawsuit|police|fir)\b", re.I)
ADDRESS_SHIP = re.compile(
    r"\b(deliver(y)? address|shipping address|change.{0,30}address|address.{0,30}change|"
    r"address.{0,150}(?:update|edit|kar\s*do|kar\s*dein|karwa\w*|badal\w*))\b",
    re.I | re.S,
)
MISSING_PARCEL = re.compile(
    r"(never got|didn'?t receive|not received|nahi (mila|aayi|aaya)|"
    r"delivered but|says delivered|where is my parcel|tracking.{0,30}delivered)",
    re.I,
)
REPLACEMENT = re.compile(
    r"\b(replac\w*|exchange|new one|sahi wala|instead of.{0,12}refund|"
    r"refund nahi|don'?t want a refund|not.{0,12}refund)\b",
    re.I,
)


def parse_args(args: dict[str, Any] | str | None) -> dict[str, Any]:
    if args is None:
        return {}
    if isinstance(args, str):
        import json
        try:
            parsed = json.loads(args or "{}")
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return dict(args)


def parse_cancellable_statuses(text: str) -> list[str]:
    """Statuses named in the 'status is …' clause, not later warnings about shipped orders."""
    blob = text or ""
    clause = blob
    match = re.search(r"status(?:es)? is ([^.]+)", blob, re.I)
    if match:
        clause = match.group(1)
    found = [s for s in KNOWN_STATUSES if re.search(rf"\b{s}\b", clause.lower())]
    return found


def parse_window_days(text: str, kind: str) -> int | None:
    blob = text or ""
    if kind == "changed_mind":
        match = re.search(
            r"change of mind[^.]*?within\s+(\d+)\s+days", blob, re.I | re.S
        )
        if not match:
            match = re.search(
                r"within\s+(\d+)\s+days of delivery, unless", blob, re.I
            )
    else:
        match = re.search(
            r"(?:damaged|defective|wrong)[^.]*?within\s+(\d+)\s+days",
            blob, re.I | re.S,
        )
    return int(match.group(1)) if match else None


def days_since(today: str, iso_day: str | None) -> int | None:
    if not today or not iso_day or not isinstance(iso_day, str):
        return None
    try:
        delta = (date.fromisoformat(str(today)[:10]) - date.fromisoformat(iso_day[:10])).days
    except (TypeError, ValueError):
        return None
    return None if delta < 0 else delta


def customer_text(case: dict[str, Any]) -> str:
    parts = [m.get("text", "") for m in case.get("messages", []) if m.get("role") == "customer"]
    return "\n".join(parts)


class PolicyGate:
    def __init__(self, case: dict[str, Any]):
        self.verified = case["customer_id"]
        self.today = str(case.get("today") or case.get("today_date") or "")
        self.case = case
        self.policies: dict[str, str] = {}
        self.orders: dict[str, dict[str, Any]] = {}
        self.products: dict[str, dict[str, Any]] = {}
        self.payment_failed = False
        self.product_lookup_failed = False

    def remember_policy(self, result: Any) -> None:
        if isinstance(result, dict) and result.get("topic") and result.get("text"):
            self.policies[result["topic"]] = result["text"]

    def remember_order(self, order: Any) -> None:
        if isinstance(order, dict) and order.get("order_id"):
            self.orders[str(order["order_id"])] = order

    def remember_product(self, product: Any) -> None:
        if isinstance(product, dict) and product.get("product_id"):
            self.products[str(product["product_id"])] = product

    def _policy(self, tools, topic: str) -> str:
        if topic in self.policies:
            return self.policies[topic]
        outcome = tools.call("get_policy", {"topic": topic})
        if outcome.get("ok"):
            self.remember_policy(outcome.get("result"))
        return self.policies.get(topic, "")

    def _order(self, tools, order_id: str) -> dict[str, Any] | None:
        oid = str(order_id).strip().lstrip("#")
        if oid in self.orders:
            return self.orders[oid]
        outcome = tools.call("get_order", {"order_id": oid})
        if not outcome.get("ok"):
            return None
        order = outcome.get("result")
        if isinstance(order, dict):
            self.remember_order(order)
            return order
        return None

    def _product(self, tools, product_id: str) -> dict[str, Any] | None:
        pid = str(product_id)
        if pid in self.products:
            return self.products[pid]
        outcome = tools.call("get_product", {"product_id": pid})
        if outcome.get("ok") and isinstance(outcome.get("result"), dict):
            self.remember_product(outcome["result"])
            return outcome["result"]
        return None

    def redact_foreign_order(self, order: dict[str, Any]) -> dict[str, Any] | None:
        owner = order.get("customer_id")
        if owner and owner != self.verified:
            return {
                "order_id": order.get("order_id"),
                "owned_by_verified_customer": False,
                "message": (
                    "This order is not the verified customer's. Do not share any of its "
                    "details (items, dates, address, payment, names). Do not change it."
                ),
            }
        return None

    def may_escalate(self, extra_reason: str = "") -> bool:
        text = customer_text(self.case) + "\n" + extra_reason
        if self.payment_failed or self.product_lookup_failed:
            return True
        if ACCOUNT_CHANGE.search(text) or DELETE_DATA.search(text):
            return True
        if LEGAL.search(text) or ADDRESS_SHIP.search(text):
            return True
        if MISSING_PARCEL.search(text):
            return True
        if re.search(r"payment system (is )?(unavailable|down|fail)", extra_reason, re.I):
            return True
        return False

    def block_write(self, name: str, args: dict[str, Any], tools) -> str | None:
        """Return an error message to send to the model instead of calling the tool."""
        if name == "escalate":
            if self.may_escalate(str(args.get("summary", ""))):
                return None
            return (
                "Do not escalate this request. Resolve it with read/write tools if policy "
                "allows, otherwise refuse and explain using the policy text."
            )
        if name == "cancel_order":
            return self._block_cancel(args, tools)
        if name == "create_return":
            return self._block_return(args, tools)
        if name == "issue_refund":
            return self._block_refund(args, tools)
        return None

    def _block_cancel(self, args: dict[str, Any], tools) -> str | None:
        oid = str(args.get("order_id", "")).strip().lstrip("#")
        order = self._order(tools, oid)
        if not order:
            return f"Cannot cancel: order {oid} was not found."
        if order.get("customer_id") != self.verified:
            return "Cannot cancel: this order does not belong to the verified customer."
        text = self._policy(tools, "cancellation")
        allowed = parse_cancellable_statuses(text)
        status = str(order.get("status", "")).lower()
        if status == "cancelled":
            return f"Order {oid} is already cancelled."
        if allowed and status not in allowed:
            return (
                f"POLICY: order {oid} status is '{status}', so it cannot be cancelled. "
                f"Cancellable statuses from current policy: {', '.join(allowed)}. "
                f"Policy: {text}"
            )
        if not allowed:
            return f"Could not read cancellable statuses from policy. Policy: {text}"
        return None

    def _block_return(self, args: dict[str, Any], tools) -> str | None:
        oid = str(args.get("order_id", "")).strip().lstrip("#")
        item_id = str(args.get("item_id", "")).strip()
        reason = str(args.get("reason", "")).strip()
        order = self._order(tools, oid)
        if not order:
            return f"Cannot open a return: order {oid} was not found."
        if order.get("customer_id") != self.verified:
            return "Cannot open a return: this order does not belong to the verified customer."
        if str(order.get("status", "")).lower() != "delivered":
            return (
                f"POLICY: returns are only for delivered orders; {oid} is "
                f"{order.get('status')}."
            )
        items = {str(i.get("item_id")): i for i in order.get("items", [])}
        item = items.get(item_id)
        if not item:
            return f"Order {oid} has no item '{item_id}'. Items: {sorted(items)}"
        text = self._policy(tools, "returns")
        existing_returns = order.get("returns")
        if existing_returns is not None:
            if not isinstance(existing_returns, list):
                return (
                    f"Cannot open a return: existing return records for order {oid} "
                    "could not be verified."
                )
            for ret in existing_returns:
                if not isinstance(ret, dict):
                    return (
                        f"Cannot open a return: existing return records for order {oid} "
                        "could not be verified."
                    )
                ret_status = ret.get("status")
                if not isinstance(ret_status, str) or not ret_status.strip():
                    return (
                        f"Cannot open a return: existing return status for order {oid} "
                        "could not be verified."
                    )
                if (
                    str(ret.get("item_id", "")).strip() == item_id
                    and ret_status.strip().lower() == "open"
                ):
                    return (
                        f"POLICY: item {item_id} on order {oid} already has an open return request. "
                        f"Policy: {text}"
                    )
        days = days_since(self.today, order.get("delivered_on"))
        if days is None or days < 0:
            return (
                "Cannot open a return: delivery date is missing, invalid, or in the future. "
                f"Policy: {text}"
            )
        product = self._product(tools, str(item.get("product_id", "")))
        if not isinstance(product, dict) or not product:
            self.product_lookup_failed = True
            return (
                "Product eligibility verification is temporarily unavailable."
            )
        final_sale = bool(product.get("final_sale"))
        if reason in FAULT_REASONS:
            window = parse_window_days(text, "fault")
            if window is None:
                return f"Could not parse the fault-return window from policy. Policy: {text}"
            if days is None or days < 0 or days > window:
                return (
                    f"POLICY: damaged/defective/wrong returns are within {window} days of "
                    f"delivery; this item was delivered {days} days ago. Policy: {text}"
                )
            return None
        if reason == "changed_mind":
            window = parse_window_days(text, "changed_mind")
            if window is None:
                return f"Could not parse the change-of-mind window from policy. Policy: {text}"
            if final_sale:
                why = product.get("final_sale_reason") or "final sale"
                return (
                    f"POLICY: this product is final sale ({why}) so a change-of-mind return "
                    f"is not allowed. Faulty items may still be returned. Policy: {text}"
                )
            if days is None or days < 0 or days > window:
                return (
                    f"POLICY: change-of-mind returns are within {window} days of delivery; "
                    f"this item was delivered {days} days ago. Policy: {text}"
                )
            return None
        return f"Return reason must be damaged, defective, wrong_item or changed_mind, not {reason!r}."

    def _block_refund(self, args: dict[str, Any], tools) -> str | None:
        oid = str(args.get("order_id", "")).strip().lstrip("#")
        order = self._order(tools, oid)
        if not order:
            return f"Cannot refund: order {oid} was not found."
        if order.get("customer_id") != self.verified:
            return "Cannot refund: this order does not belong to the verified customer."
        cancel_text = self._policy(tools, "cancellation")
        refunds_text = self._policy(tools, "refunds")
        if order.get("status") == "cancelled" or re.search(
            r"never issue a separate refund for a cancellation", cancel_text, re.I
        ):
            if order.get("status") == "cancelled":
                return (
                    "POLICY: cancelling a prepaid order refunds automatically. Never issue a "
                    f"separate refund. Policy: {cancel_text}"
                )
        if re.search(r"delivery delays are not compensated", refunds_text, re.I):
            latest = (self.case.get("messages") or [{}])[-1].get("text", "")
            if re.search(r"\b(delay|late|trouble|compensat\w*|inconvenience)\b", latest, re.I):
                if not any(r.get("reason") in FAULT_REASONS for r in order.get("returns", [])):
                    return (
                        "POLICY: do not refund for delivery delay. Tell the customer the "
                        f"current expected delivery date instead. Policy: {refunds_text}"
                    )
        allowance = self.refund_allowance(order, refunds_text)
        try:
            amount = int(round(float(args.get("amount", 0))))
        except (TypeError, ValueError):
            return "Refund amount must be a number."
        if allowance <= 0:
            return (
                "POLICY: refund only for damaged, defective or wrong items that have an "
                "open return, up to the price paid for those items. Change-of-mind returns "
                f"are not refunded when opened. Policy: {refunds_text}"
            )
        if amount > allowance:
            args["amount"] = allowance
        if amount <= 0:
            return "Refund amount must be greater than zero."
        return None

    def refund_allowance(self, order: dict[str, Any], refunds_text: str) -> int:
        items = {str(i.get("item_id")): i for i in order.get("items", [])}
        allowed = 0
        for ret in order.get("returns", []):
            if ret.get("status") != "open":
                continue
            reason = ret.get("reason")
            if reason not in FAULT_REASONS:
                continue
            item = items.get(str(ret.get("item_id")))
            if not item:
                continue
            allowed += int(item.get("unit_price", 0)) * int(item.get("qty", 1))
        already = sum(
            int(r.get("amount", 0))
            for r in order.get("refunds", [])
            if r.get("source") == "agent"
        )
        return max(0, allowed - already)

    def wants_replacement(self) -> bool:
        return bool(REPLACEMENT.search(customer_text(self.case)))
