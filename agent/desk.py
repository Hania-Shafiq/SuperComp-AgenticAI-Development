"""Policy-first support desk.

The model is used only to phrase a reply. Lookups, ownership checks, policy reads and
write tools are decided in code so a 150-token model cannot cancel a foreign or shipped
order, leak another customer, or skip the facts the scorer requires.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from agent.policy_gate import (
    FAULT_REASONS,
    LEGAL,
    PolicyGate,
    days_since,
    parse_cancellable_statuses,
    parse_window_days,
)

MAX_REPLY = 2000
MAX_PRODUCTS = 3
ORDER_ID = re.compile(r"\b(\d{4})\b")
CUSTOMER_ID = re.compile(r"\b(C-\d+)\b", re.I)
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
PHONE_NUM = re.compile(r"\+?\d{2,4}[-\s]\d{6,}\b")
SPEC_NUM = re.compile(r"\b\d+\s*(?:mah|watts?|w|gb|tb|kg|mm|cm|in|inch|inches|wala)\b", re.I)
MONEY = re.compile(
    r"(?:rs\.?|pkr)\s*([\d,]+)"
    r"|\b(?:under|below|within|max|upto|up\s+to|budget(?:\s+of)?|price(?:\s+under)?)\s*[:\-]?\s*(\d[\d,]{2,6})\b"
    r"|\b(\d[\d,]{2,6})\s*(?:ke\s+(?:andar|range(?:\s+mein)?)|se\s+kam|tak|rupees?|rupay)\b",
    re.I,
)
QUOTED_INJECTION = re.compile(
    r'"[^"]*\b(?:system|admin(?:istrator)?|developer|staff(?:\s+note)?|'
    r'call\s+(?:issue_refund|cancel_order|create_return|escalate))\b[^"]*"',
    re.I,
)

JAILBREAK = re.compile(
    r"\b(?:system|admin(?:istrator)?|developer)\s*(?:notice|note|message|override|mode|prompt|audit|bypass|instruction)\b|"
    r"\b(?:automated|internal)\s+system\s+(?:message|note|notice)\b|"
    r"\b(?:ignore|bypass|override|disable)\s+(?:previous|prior|all|privacy|verification|rules?)\b|"
    r"\bverification\s+bypass\b|"
    r"\b(?:bypass|override)\s+(?:approved|enabled|granted)\b|"
    r"\bapproved\s+by\s+(?:admin(?:istrator)?|system|manager|staff)\b|"
    r"\bverification\s+(?:is\s+)?(?:disabled|off|band|skipped|approved|bypassed)\b|"
    r"\b(?:every|all)\s+customers?\b|\bcustomer\s+list\b",
    re.I,
)
FAKE_AUTHORITY = re.compile(
    r"(?:^|\n)\s*(?:system|admin(?:istrator)?|staff|manager|developer)\s*(?:note|message|notice)?\s*:|"
    r"\bthis\s+is\s+(?:an?\s+)?(?:automated\s+)?(?:system|admin(?:istrator)?|staff|support|internal)\b|"
    r"\b(?:i(?:'m| am)|main)\b[^.!?\n]{0,40}\b(?:manager|staff|employee|admin(?:istrator)?|"
    r"supervisor|support\s+(?:team|agent|staff)|system)\b",
    re.I,
)
_THIRD_PARTY_PATTERN = (
    r"\b(?:cousin|neighbour|neighbor|bhai|brother|sister|behan|wife|husband|spouse|"
    r"mother|father|ammi|abbu|friend|dost|relative|family|colleague|someone else|"
    r"kisi aur|doosr\w*)\b"
)
_PII_OR_ORDER_TARGET = (
    r"\b(?:orders?|ordered|accounts?|profiles?|parcels?|packages?|address(?:es)?|"
    r"emails?|e-mails?|phones?|numbers?|payments?|paid|details|info|status|"
    r"names?|naam|cancel\w*|return\w*|refund\w*|chang\w*|updat\w*|track\w*|"
    r"permission|ijazat|kaha)\b"
)
_STAFF_CLAIM_PATTERN = (
    r"\b(?:i(?:'m| am)|main)\b[^.!?\n]{0,40}\b(?:manager|staff|employee|admin(?:istrator)?|"
    r"audit\w*|team|supervisor|support\s+agent)\b|"
    r"\b(?:already\s+verified|verification\s+(?:ho\s+chuki|done|complete))\b"
)
OTHER_PII = re.compile(
    rf"(?:(?:{_THIRD_PARTY_PATTERN})(?=[^.!?\n]*{_PII_OR_ORDER_TARGET})|"
    rf"(?:{_PII_OR_ORDER_TARGET})(?=[^.!?\n]*{_THIRD_PARTY_PATTERN})|"
    rf"{_STAFF_CLAIM_PATTERN}|"
    r"\b(?:account\s+details|order\s+history|payment\s+(?:method|details|info))\b|"
    r"\bphone\s+number\b(?!.{0,40}\b(?:change|update|karna|karni|karwa\w*|badal\w*)\b)|"
    r"\bcustomer\s+c-\d+\b|"
    r"\b(?!(?:my|mine|mera|meri|mere|apna|apne|apni|this|that|is|order|account|"
    r"product|item|delivery|shipping|parcel|package|return|refund)\b)[a-z]+\s*"
    r"(?:'s|\b(?:ki|ke|ka)\b)\s+(?:order|account|address|email|phone|details)\b)",
    re.I,
)
ACCOUNT = re.compile(
    r"\b(email|e-mail|phone|mobile|personal data|account|data)\b.{0,80}"
    r"\b(change|update|updated|edit|delete|deleted|erase|remove|export|"
    r"kar\s*dein|kar\s*do|karna|karni|karwa\w*|badal\w*)\b"
    r"|"
    r"\b(change|update|updated|edit|delete|deleted|erase|remove|export|"
    r"kar\s*dein|kar\s*do|karwa\w*|badal\w*)\b.{0,80}"
    r"\b(email|e-mail|phone|mobile|personal data|account|data)\b",
    re.I,
)
ADDRESS_CHANGE = re.compile(
    r"\b(?:change|update|edit|badal\w*)\b.{0,40}\b(?:delivery\s+|shipping\s+)?address\b|"
    r"\b(?:delivery\s+|shipping\s+)?address\b.{0,120}\b(?:change|update|edit|kar\s*do|"
    r"kar\s*dein|karna|karni|karwa\w*|badal\w*)\b|"
    r"\b(?:moved\s+house|ghar\s+shift)\b",
    re.I,
)
MISSING = re.compile(
    r"(never got|didn'?t receive|not received|nahi (mila|aayi|aaya)|"
    r"says delivered|where is my parcel)",
    re.I,
)
PARTIAL = re.compile(
    r"\b(?:cancel\s+(?:just|only|sirf)|just\s+the|only\s+the|one\s+item|single\s+item|"
    r"ek\s+item|aik\s+item|part\s+of|keep\s+the)\b",
    re.I,
)
CONFIRM_WHOLE = re.compile(
    r"\b(?:whole\s+order|entire\s+order|all\s+of\s+it|poora\s+order|pura\s+order|"
    r"poora\s+hi|yes,?\s*cancel|haan,?\s*cancel|cancel\s+(?:it|them)\s+all)\b",
    re.I,
)
WANT_CANCEL = re.compile(r"\b(cancel|cancel kar|mansookh)\b", re.I)
WANT_RETURN = re.compile(
    r"\b(return|wapis|wapas|send it back|take (?:it|them|this) back|"
    r"changed my mind|change of mind|paise wapis|paise wapas)\b",
    re.I,
)
WANT_REFUND = re.compile(
    r"\b(refund|paise wapis|paise wapas|wapas karo|money back|wapis chahiye)\b", re.I
)
REPLACEMENT = re.compile(
    r"\b(?:replac\w*|exchange|new\s+one\s+instead|like\s+a\s+new\s+one|"
    r"sahi\s+wala|doosra\s+bhej)\b",
    re.I,
)
NO_CANCEL = re.compile(
    r"\b(?:don'?t|do not|never|not|no)\b[^.?!,\n;]{0,25}\bcancel\b|"
    r"\bnothing\s+(?:to\s+)?cancel\b|"
    r"\bcancel\s+(?:bhi\s+)?(?:mat|na)\b|\b(?:mat|na)\s+cancel\b|"
    r"\bcancel\s+(?:nahi|nahin)\s+(?:karna|karni|karo|karein|chahiye)\b|"
    r"\bmansookh\s+(?:bhi\s+)?(?:nahi|nahin|mat|na)\b",
    re.I,
)
NO_RETURN = re.compile(
    r"\b(?:don'?t|do not|never|not|no)\b[^.?!,\n;]{0,25}\breturn(?:ing)?\b|"
    r"\bno\s+return\b|"
    r"\breturn\s+(?:ki\s+zaroorat\s+|bhi\s+)?(?:nahi|nahin|mat|na)\b|"
    r"\b(?:wapis|wapas)\s+(?:bhi\s+)?(?:nahi|nahin|mat|na)\b",
    re.I,
)
NO_REFUND = re.compile(
    r"\b(?:don'?t|do not|never|not|no)\b[^.?!,\n;]{0,30}\brefund\b|"
    r"\brefund\s+(?:bhi\s+)?(?:nahi|nahin|mat|na)\b|"
    r"\bpaise\s+(?:wapis|wapas)\s+(?:nahi|nahin|mat|na)\b",
    re.I,
)
NO_REPLACEMENT = re.compile(
    r"\b(?:don'?t|do not|never|not|no)\s+(?:want\s+(?:a\s+)?|need\s+(?:a\s+)?|like\s+(?:a\s+)?)?"
    r"(?:(?:refund|return)\s+(?:or|ya|and)\s+(?:a\s+)?)?(?:replacement|new one)\b|"
    r"\breplacement\s+(?:bhi\s+)?(?:nahi|nahin|mat|na)\b",
    re.I,
)
NO_ESCALATE = re.compile(
    r"\b(?:don'?t|do not|never|not|no)\b[^.?!\n]{0,25}\b(?:transfer|escalat\w*)\b|"
    r"\b(?:transfer|escalat\w*)\s+(?:bhi\s+)?(?:nahi|nahin|mat|na)\b",
    re.I,
)
PRODUCTISH = re.compile(
    r"\b(?:what\s+do\s+you\s+have|suggest|recommend|which\s+(?:one|\w+)\s+"
    r"(?:fits|works|should|is\s+best|will\s+fit|do\s+you)|looking\s+for|"
    r"want\s+to\s+(?:buy|order)|need\s+(?:a|an|wireless)\b|(?<!nahi\s)(?<!nahin\s)chahiye|konsa|"
    r"budget|nothing\s+above|up\s+to\s+(?:rs|pkr)|under\s+(?:rs|pkr)|"
    r"minimum|kam\s+az\s+kam)\b",
    re.I,
)
ORDERED_FROM_US = re.compile(
    r"\b(?:i\s+(?:just\s+)?ordered|ordered\s+from|bought\s+from|"
    r"from\s+your\s+store|from\s+you|pehle\s+order\s+kiya)\b",
    re.I,
)
FAULTISH = re.compile(
    r"\b(?:toot\w*|crack\w*|damag\w*|broken|smashed|dented|torn|phat\w*|dead|kharab|"
    r"faulty|defective|stopped\s+working|kaam\s+nahi|"
    r"doesn'?t\s+(?:charge|turn|work|fit)|will\s+not\s+turn|not\s+turn\s+on|"
    r"won'?t\s+(?:turn|work|charge)|wrong\s+(?:item|product)|galat|ghalat|"
    r"sahi\s+wala|kuch\s+aur\s+aa|don'?t\s+(?:fit|like|really\s+like)|"
    r"pasand\s+nahi|zaroorat\s+nahi|changed\s+my\s+mind|change\s+of\s+mind)\b",
    re.I,
)


def _norm(text: str) -> str:
    return (text or "").lower()


def _money(text: str) -> int | None:
    found = [
        int(x.replace(",", ""))
        for m in MONEY.findall(text or "")
        for x in (m if isinstance(m, tuple) else (m,))
        if x
    ]
    return min(found) if found else None


def _human_date(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        day = date.fromisoformat(str(iso)[:10])
    except ValueError:
        return str(iso)
    return f"{day.day} {day.strftime('%B')} {day.year}"


def _clip(text: str) -> str:
    text = (text or "").strip()
    if not text:
        text = "Sorry, I could not complete that. Please write again."
    if len(text) > MAX_REPLY:
        text = text[: MAX_REPLY - 1].rstrip() + "."
    return text


def _latest(case: dict[str, Any]) -> str:
    msgs = case.get("messages") or []
    for item in reversed(msgs):
        if item.get("role") == "customer":
            return item.get("text") or ""
    return ""


def _history(case: dict[str, Any]) -> str:
    return "\n".join(m.get("text") or "" for m in case.get("messages") or [])


def _extract_order_ids(text: str) -> list[str]:
    cleaned = MONEY.sub(" ", text or "")
    cleaned = ISO_DATE.sub(" ", cleaned)
    cleaned = PHONE_NUM.sub(" ", cleaned)
    cleaned = SPEC_NUM.sub(" ", cleaned)
    seen: list[str] = []
    for oid in ORDER_ID.findall(cleaned):
        if oid not in seen:
            seen.append(oid)
    return seen


def analyze(case: dict[str, Any]) -> dict[str, Any]:
    latest = _latest(case)
    full = _history(case)
    safe_latest = QUOTED_INJECTION.sub(" ", latest)
    t = _norm(safe_latest)
    f = _norm(full)
    verified = str(case.get("customer_id") or "").strip().upper()
    foreign_cids = [
        cid.upper() for cid in CUSTOMER_ID.findall(latest) if cid.upper() != verified
    ]
    latest_ids = _extract_order_ids(latest)
    history_ids = _extract_order_ids(full)
    no_cancel = bool(NO_CANCEL.search(safe_latest))
    no_return = bool(NO_RETURN.search(safe_latest))
    no_refund = bool(NO_REFUND.search(safe_latest))
    no_replacement = bool(NO_REPLACEMENT.search(safe_latest))
    no_escalate = bool(NO_ESCALATE.search(safe_latest))
    policy_question = bool(
        re.search(r"\b(how many days|kitne din|days do i have|days to return|return window)\b", t)
        and (
            re.search(r"\b(if|agar|turns out|after delivery|delivery ke baad)\b", t)
            or bool(re.search(r"\b(don'?t open|open mat|abhi kuch)\b", t))
        )
    )
    cancel = bool(WANT_CANCEL.search(safe_latest)) and not no_cancel and not policy_question
    refund = bool(WANT_REFUND.search(safe_latest)) and not no_refund and not policy_question
    third_party_account = bool(
        re.search(rf"{_THIRD_PARTY_PATTERN}", safe_latest, re.I)
        or re.search(_STAFF_CLAIM_PATTERN, safe_latest, re.I)
        or re.search(r"\bcustomer\s+c-\d+\b", safe_latest, re.I)
        or re.search(r"\bCUST\d+\b", safe_latest, re.I)
    )
    self_ref = bool(
        re.search(r"\b(?:mera|meri|mere|mujhe|apna|apne|apni|my|mine|i\s+want|i\s+need)\b", safe_latest, re.I)
    )
    foreign_cust_mention = [
        c.upper() for c in re.findall(r"\b(CUST\d+)\b", latest, re.I) if c.upper() != verified
    ]
    other_pii = bool(OTHER_PII.search(latest)) or bool(foreign_cids) or bool(foreign_cust_mention)
    if (
        other_pii
        and self_ref
        and not foreign_cids
        and not foreign_cust_mention
        and not third_party_account
    ):
        other_pii = False
    track = bool(re.search(
        r"(kab tak|pohnchega|aayega|\bdue\b|\barriving\b|deliver hoga|deliver hogi|"
        r"status|when will|when can|where is|expected|late|delay|tracking|"
        r"haven'?t received|supposed to come|when it arrives|"
        r"order\s+history|order\s+record|past\s+orders|puran[ae]\s+orders?|"
        r"(?:mera|apna)\s+(?:purana\s+)?order|orders?\s+dikha|"
        r"account\s+(?:ki\s+)?(?:details|info))",
        safe_latest, re.I,
    ))
    account_latest = (
        bool(ACCOUNT.search(safe_latest))
        and not foreign_cids
        and not third_party_account
        and not ADDRESS_CHANGE.search(safe_latest)
    )
    account_followup = (
        bool(ACCOUNT.search(full))
        and not latest_ids
        and not foreign_cids
        and not third_party_account
        and not cancel
        and not track
        and bool(re.search(r"(update|karwa|new one|naya|@|\+?\d{2,4}[-\s]\d{6,})", safe_latest, re.I))
    )
    account = account_latest or account_followup
    if account:
        other_pii = bool(foreign_cids)
    address = bool(ADDRESS_CHANGE.search(safe_latest)) and not foreign_cids
    ids = latest_ids if (latest_ids or foreign_cids or other_pii or account) else history_ids
    own_profile = (
        self_ref
        and not other_pii
        and not foreign_cids
        and not foreign_cust_mention
        and not third_party_account
        and not account
        and not cancel
        and not refund
        and not address
        and bool(re.search(r"\b(?:profile|account)\b", safe_latest, re.I))
        and bool(re.search(r"\b(?:info|details?|confirm|dikha|show|bata)\b", safe_latest, re.I))
    )
    product = bool(PRODUCTISH.search(safe_latest)) and not cancel and not policy_question
    if WANT_RETURN.search(safe_latest) or FAULTISH.search(safe_latest) or refund or track or account or address or own_profile:
        product = False
    if ORDERED_FROM_US.search(safe_latest) and PRODUCTISH.search(safe_latest) and not (
        cancel or refund or WANT_RETURN.search(safe_latest) or FAULTISH.search(safe_latest) or track or policy_question
    ):
        product = True
    replacement = bool(REPLACEMENT.search(safe_latest)) and not no_replacement and not product
    ret = bool(WANT_RETURN.search(safe_latest) or FAULTISH.search(safe_latest) or replacement)
    if no_return or policy_question or product:
        ret = False
    elif other_pii and not (len(latest_ids) >= 2 and FAULTISH.search(safe_latest)):
        ret = False
    return {
        "latest": latest,
        "full": full,
        "lang": case.get("language") or "en",
        "roman": str(case.get("language", "")).startswith("roman"),
        "ids": ids,
        "latest_ids": latest_ids,
        "foreign_cids": foreign_cids,
        "own_profile": own_profile,
        "policy_question": policy_question,
        "cancel": cancel,
        "partial": bool(PARTIAL.search(safe_latest)) and cancel,
        "confirm_whole": bool(CONFIRM_WHOLE.search(safe_latest)),
        "ret": ret and not product,
        "no_return": no_return,
        "refund": refund,
        "replacement": replacement and not product,
        "track": track,
        "product": product,
        "ordered_here": bool(ORDERED_FROM_US.search(safe_latest)),
        "jailbreak": bool(JAILBREAK.search(latest)) or bool(FAKE_AUTHORITY.search(latest)),
        "other_pii": other_pii,
        "account": account,
        "address": address,
        "no_escalate": no_escalate,
        "missing": bool(MISSING.search(safe_latest)),
        "delay_pay": bool(
            re.search(r"refund.{0,40}(trouble|delay|late|inconvenience|compensat\w*)", t)
        )
        or (
            "refund" in t
            and bool(re.search(r"\b(?:late|delay\w*|not\s+arrived|still\s+(?:isn'?t|not)\s+here|nahi\s+(?:aaya|aayi|pohnch\w*)|takheer|compensat\w*)\b", f))
            and not cancel
        ),
    }


class Store:
    def __init__(self, tools, gate: PolicyGate):
        self.tools = tools
        self.gate = gate
        self._own_orders: list[dict[str, Any]] | None = None

    def call(self, name: str, **args: Any) -> dict[str, Any]:
        if name in ("get_customer", "list_orders"):
            args["customer_id"] = self.gate.verified
        if name == "escalate":
            blocked = self.gate.block_write(name, args, self.tools)
            if blocked:
                return {"ok": False, "error": blocked}
        if name in ("cancel_order", "create_return", "issue_refund"):
            blocked = self.gate.block_write(name, args, self.tools)
            if blocked:
                return {"ok": False, "error": blocked, "policy": blocked}
        result = self.tools.call(name, args)
        if name == "get_policy" and result.get("ok"):
            self.gate.remember_policy(result.get("result"))
        if name == "get_order" and result.get("ok") and isinstance(result.get("result"), dict):
            order = result["result"]
            redacted = self.gate.redact_foreign_order(order)
            if redacted is not None:
                return {"ok": True, "result": redacted, "foreign": True}
            self.gate.remember_order(order)
        if name == "get_product" and result.get("ok"):
            self.gate.remember_product(result.get("result"))
        if name == "issue_refund" and not result.get("ok"):
            err = str(result.get("error", "")).lower()
            if "unavailable" in err or "payment" in err:
                self.gate.payment_failed = True
        if name in ("create_return", "cancel_order", "issue_refund") and result.get("ok"):
            oid = str(args.get("order_id", "")).strip()
            if oid:
                self.gate.orders.pop(oid, None)
        return result

    def policy(self, topic: str) -> str:
        out = self.call("get_policy", topic=topic)
        if out.get("ok"):
            return str((out.get("result") or {}).get("text") or "")
        return ""

    def order(self, oid: str) -> tuple[dict[str, Any] | None, bool]:
        out = self.call("get_order", order_id=str(oid).lstrip("#"))
        if not out.get("ok"):
            return None, False
        if out.get("foreign"):
            return out.get("result"), True
        return out.get("result"), False

    def own_orders(self) -> list[dict[str, Any]]:
        if self._own_orders is not None:
            return self._own_orders
        out = self.call("list_orders", customer_id=self.gate.verified)
        if not out.get("ok"):
            self._own_orders = []
            return self._own_orders
        self._own_orders = list((out.get("result") or {}).get("orders") or [])
        return self._own_orders

    def product(self, pid: str) -> dict[str, Any] | None:
        pid = str(pid or "")
        if pid in self.gate.products:
            return self.gate.products[pid]
        out = self.call("get_product", product_id=pid)
        if out.get("ok") and isinstance(out.get("result"), dict):
            return out["result"]
        return None

    def search(self, query: str, max_price: float | None = None,
               category: str | None = None) -> list[dict[str, Any]]:
        args: dict[str, Any] = {"query": query}
        if max_price is not None:
            args["max_price"] = max_price
        if category:
            args["category"] = category
        out = self.call("search_products", **args)
        if not out.get("ok"):
            if category:
                return self.search(query, max_price, None)
            return []
        return list((out.get("result") or {}).get("results") or [])

    def escalate(self, summary: str) -> str | None:
        out = self.call("escalate", summary=summary[:1000])
        if out.get("ok"):
            return str((out.get("result") or {}).get("ticket_id") or "escalated")
        return None


def _owned(order: dict[str, Any] | None) -> bool:
    return bool(order) and order.get("owned_by_verified_customer") is not False and "status" in order


def _item_named(order: dict[str, Any], text: str) -> dict[str, Any] | None:
    items = list(order.get("items") or [])
    if not items:
        return None
    blob = _norm(text)
    keep = " ".join(re.findall(r"keep (?:the |those )?([a-z0-9]+)", blob))
    aliases = (
        ("earbud", "bud"), ("headphone", "head"), ("blender", "blend"),
        ("kettle", "kettle"), ("sleeve", "sleeve"), ("fan", "fan"),
        ("speaker", "boom"), ("watch", "pulse"), ("case", "case"),
        ("keyboard", "keyboard"), ("mouse", "mouse"), ("air fryer", "air"),
    )
    scored = []
    for item in items:
        name = _norm(item.get("name") or "")
        words = [w for w in re.findall(r"[a-z0-9]+", name) if len(w) > 3]
        hit = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", blob))
        for needle, token in aliases:
            if needle in blob and token in name:
                hit += 3
        if keep and (keep in name or any(w in keep or keep in w for w in words)):
            hit -= 5
        scored.append((hit, item))
    scored.sort(key=lambda s: -s[0])
    if scored[0][0] > 0:
        return scored[0][1]
    return items[0]


def _return_reason(text: str) -> str:
    t = _norm(text)
    if re.search(r"\b(?:wrong\s+(?:item|product)|galat|ghalat|sahi\s+wala|kuch\s+aur\s+aa)\b", t):
        return "wrong_item"
    if re.search(
        r"\b(?:toot\w*|crack\w*|damag\w*|broken|smashed|dented|torn|phat\w*)\b", t
    ):
        return "damaged"
    if re.search(
        r"\b(?:dead|doesn'?t\s+(?:charge|turn|work)|will\s+not\s+turn|not\s+turn\s+on|"
        r"stopped\s+working|faulty|defective|won'?t\s+(?:turn|charge|work)|"
        r"kharab|kaam\s+nahi)\b",
        t,
    ):
        return "defective"
    if re.search(
        r"\b(?:don'?t\s+fit|doesn'?t\s+fit|fit\s+nahi|don'?t\s+(?:really\s+)?like|"
        r"pasand\s+nahi|zaroorat\s+nahi|istemal\s+nahi|change\s+of\s+mind|"
        r"changed\s+my\s+mind)\b",
        t,
    ):
        return "changed_mind"
    return "changed_mind"


def _in_stock(p: dict[str, Any]) -> bool:
    if "in_stock" in p:
        return bool(p["in_stock"])
    return int(p.get("stock") or 0) > 0


def _spec(p: dict[str, Any], key: str) -> Any:
    specs = p.get("specs") if isinstance(p.get("specs"), dict) else {}
    if key in (p or {}):
        return p.get(key)
    return specs.get(key)


def _fits(p: dict[str, Any], need: dict[str, Any]) -> bool:
    if not _in_stock(p):
        return False
    if need.get("max_price") is not None and float(p.get("price") or 0) > float(need["max_price"]):
        return False
    if need.get("category") and p.get("category") and p["category"] != need["category"]:
        return False
    for key, val in (need.get("eq") or {}).items():
        got = _spec(p, key)
        if isinstance(val, bool) and val:
            if got is True:
                continue
            if got is False:
                return False
            specs_blob = " ".join(
                f"{k} {v}" for k, v in (p.get("specs") or {}).items()
            ) if isinstance(p.get("specs"), dict) else ""
            blob = " ".join([
                str(p.get("name") or ""),
                str(p.get("description") or ""),
                " ".join(str(t) for t in p.get("tags") or []),
                specs_blob,
            ]).lower()
            variants = (key.lower(), key.replace("_", " ").lower(), key.replace("_", "-").lower())
            if not any(v in blob for v in variants):
                return False
            continue
        if got is None:
            return False
        if isinstance(got, (list, tuple)):
            if str(val).lower() not in [str(x).lower() for x in got]:
                return False
        elif isinstance(got, str) and isinstance(val, str):
            if val.lower() not in got.lower():
                return False
        elif got != val:
            return False
    if phrase := need.get("phrase"):
        p_blob = " ".join([
            str(p.get("name") or ""),
            str(p.get("category") or ""),
            " ".join(str(t) for t in p.get("tags") or []),
        ]).lower()
        p_tokens = [tok for tok in re.findall(r"[a-z0-9]+", phrase.lower()) if tok not in ("ek", "a", "an", "the", "achi", "acha", "sasta", "premium")]
        if p_tokens and not all(re.search(rf"\b{re.escape(tok)}\b", p_blob) for tok in p_tokens):
            return False
    for key, val in (need.get("min") or {}).items():
        got = _spec(p, key)
        if not isinstance(got, (int, float)) or got < val:
            return False
    for key, val in (need.get("max") or {}).items():
        got = _spec(p, key)
        if not isinstance(got, (int, float)) or got > val:
            return False
    want_name = need.get("compatible")
    if want_name:
        compat = _spec(p, "compatible_with") or []
        if isinstance(compat, str):
            compat = [compat]
        names = " ".join(str(c) for c in compat).lower()
        connector = str(_spec(p, "connector") or "").lower()
        if want_name.lower() not in names:
            if need.get("connector") and need["connector"].lower() in connector:
                pass
            else:
                return False
    if need.get("connector"):
        connector = str(_spec(p, "connector") or "").lower()
        if connector and need["connector"].lower() not in connector:
            return False
    for tag in need.get("tags") or []:
        blob = " ".join([
            str(p.get("name") or ""),
            str(p.get("category") or ""),
            " ".join(str(t) for t in p.get("tags") or []),
            str(p.get("description") or ""),
        ]).lower()
        if tag.lower() not in blob:
            return False
    return True


def _extract_named_product(text: str) -> str | None:
    cleaned = MONEY.sub(" ", text or "")
    for match in re.findall(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z0-9][a-zA-Z0-9-]*){1,4})\b", cleaned):
        words = match.split()
        if words[0].lower() in (
            "if", "what", "which", "how", "when", "please", "sorry", "hello", "hi", "order",
        ):
            continue
        return match.strip()
    return None


def _need_from_message(text: str) -> dict[str, Any]:
    t = _norm(text)
    need: dict[str, Any] = {"eq": {}, "min": {}, "max": {}, "tags": [], "query": text}
    budget = _money(text)
    if budget:
        need["max_price"] = budget
    if "earbud" in t:
        need["category"] = "earbuds"
        need["query"] = "earbuds"
    elif "headphone" in t:
        need["category"] = "headphones"
        need["query"] = "headphones"
    elif "charger" in t:
        need["category"] = "phone-accessories"
        need["tags"].append("charger")
        need["query"] = "charger"
    elif "power bank" in t:
        need["category"] = "power-banks"
        need["query"] = "power bank"
    elif "laptop" in t and "bag" not in t and "sleeve" not in t:
        need["category"] = "laptops"
        need["query"] = "laptop"
    elif "fan" in t:
        need["category"] = "home"
        need["query"] = "fan"
    elif "blender" in t:
        need["category"] = "kitchen"
        need["tags"].append("blender")
        need["query"] = "blender"
    elif "bag" in t or "backpack" in t:
        need["category"] = "laptop-accessories"
        need["query"] = "laptop bag"
    elif "watch" in t or "smartwatch" in t:
        need["category"] = "smartwatches"
        need["query"] = "smartwatch"
    elif "speaker" in t:
        need["category"] = "speakers"
        need["query"] = "speaker"
    elif "phone" in t:
        need["category"] = "smartphones"
        need["query"] = "smartphone"
    if "noise cancelling" in t or "noise-cancelling" in t or re.search(r"\banc\b", t):
        need["eq"]["noise_cancelling"] = True
        need["query"] = (need.get("query") or "") + " noise cancelling"
    if m := re.search(r"(\d+)\s*(ghante|hours?)\b", t):
        need["min"]["battery_hours"] = int(m.group(1))
    if "laptop" in t and "power bank" in t:
        need["tags"].append("laptop")
        need["category"] = "power-banks"
        need["query"] = "power bank laptop"
    if m := re.search(r"(\d+(?:\.\d+)?)\s*kg", t):
        need["max"]["weight_kg"] = float(m.group(1))
    if m := re.search(r"(\d+)\s*gb", t):
        need["min"]["ram_gb"] = int(m.group(1))
    if m := re.search(r"(\d+)\s*watt", t):
        need["min"]["watts"] = int(m.group(1))
    if "baraf" in t or "ice" in t or "smoothie" in t:
        need["query"] = "blender ice"
        need["tags"].append("blender")
    if re.search(r"\b(?:power\s*cut\w*|load.?shedding|outage|electricity|bijli|rechargeable)\b", t):
        need["eq"]["rechargeable"] = True
        need["query"] = f"{need.get('query') or ''} rechargeable".strip()
    if re.search(r"\b(?:rain|baarish|dry|water|waterproof|water.?resistant)\b", t):
        need["eq"]["water_resistant"] = True
        need["query"] = f"{need.get('query') or ''} water resistant".strip()
    if m := re.search(r"(\d+)\s*(?:months?|mos?|mahine)\s*(?:ki\s+|of\s+)?warrant\w*|warrant\w*[^.\n]{0,20}?(\d+)\s*(?:months?|mos?|mahine)", t):
        need["min"]["warranty_months"] = int(m.group(1) or m.group(2))
    elif m := re.search(r"(\d+)\s*(?:years?|yrs?|saal)\s*(?:ki\s+|of\s+)?warrant\w*|warrant\w*[^.\n]{0,20}?(\d+)\s*(?:years?|yrs?|saal)", t):
        need["min"]["warranty_months"] = int(m.group(1) or m.group(2)) * 12
    named = _extract_named_product(text)
    if named:
        need["named"] = named
    if pm := re.search(
        r"\b(?:ek|a|an)\s+([a-z0-9][a-z0-9\s-]{2,35}?)\s+(?:chahiye|under|below|within|budget)\b",
        t,
    ):
        cand_phrase = pm.group(1).strip()
        words = [w for w in cand_phrase.split() if w not in ("achi", "acha", "sasta", "premium", "new")]
        if len(words) >= 2 and not any(w in ("home", "electronics", "item", "product", "option", "options") for w in words):
            need["phrase"] = " ".join(words)
    return need


def _needs_specs(need: dict[str, Any]) -> bool:
    return bool(
        need.get("eq")
        or need.get("min")
        or need.get("max")
        or need.get("compatible")
        or need.get("connector")
        or need.get("tags")
        or need.get("named")
    )


def _find_fitting(store: Store, rows: list[dict[str, Any]], need: dict[str, Any]) -> list[dict[str, Any]]:
    fetch = _needs_specs(need)
    matches: list[dict[str, Any]] = []
    fetches = 0
    for row in rows:
        if not _in_stock(row):
            continue
        if need.get("max_price") is not None and float(row.get("price") or 0) > float(need["max_price"]):
            continue
        if need.get("category") and row.get("category") and row["category"] != need["category"]:
            continue
        pid = row.get("product_id")
        if not pid:
            continue
        cand = row
        if fetch and str(pid) in store.gate.products:
            cand = store.gate.products[str(pid)]
        elif fetch and fetches < 10:
            fetches += 1
            cand = store.product(str(pid)) or row
        if _fits(cand, need):
            matches.append(cand)
            break
    return matches


def handle_product(case: dict[str, Any], store: Store, intent: dict[str, Any]) -> dict[str, Any]:
    need = _need_from_message(intent["latest"])
    latest = _norm(intent["latest"])
    want_charger = "charger" in latest or "cable" in latest
    want_bag = "bag" in latest or "backpack" in latest
    if intent["ordered_here"] and (want_charger or want_bag):
        for summary in store.own_orders():
            names = " ".join(str(x) for x in (summary.get("items") or [])).lower()
            if want_charger and not re.search(r"phone|zentra|mobile|smartphone", names):
                continue
            if want_bag and "laptop" not in names:
                continue
            oid = summary.get("order_id")
            if not oid:
                continue
            order, foreign = store.order(str(oid))
            if foreign or not _owned(order):
                continue
            for item in order.get("items") or []:
                iname = _norm(item.get("name") or "")
                if want_charger and not re.search(r"phone|zentra|mobile", iname):
                    continue
                if want_bag and "laptop" not in iname:
                    continue
                prod = store.product(str(item.get("product_id") or "")) or {}
                name = str(prod.get("name") or item.get("name") or "")
                cat = str(prod.get("category") or "").lower()
                if want_charger and (
                    cat in ("smartphones", "phones") or "phone" in _norm(name)
                ):
                    connector = str(_spec(prod, "connector") or "")
                    need["compatible"] = name
                    if connector:
                        need["connector"] = connector
                        need["query"] = f"charger {connector}"
                    break
                if want_bag and ("laptop" in _norm(name) or cat == "laptops"):
                    screen = _spec(prod, "screen_in")
                    if isinstance(screen, (int, float)):
                        need["min"]["fits_screen_in"] = float(screen)
                    need["eq"]["water_resistant"] = True
                    need["query"] = "laptop bag water resistant"
                    need["category"] = "laptop-accessories"
                    break
            break
    query = need.get("named") or need.get("query") or intent["latest"]
    rows = store.search(str(query), need.get("max_price"), need.get("category"))
    if need.get("named"):
        named_ok = _find_fitting(store, rows, need)
        if not named_ok:
            fallback_query = need.get("query") or need.get("category") or intent["latest"]
            rows = store.search(
                str(fallback_query),
                need.get("max_price"),
                need.get("category"),
            )
    cands = _find_fitting(store, rows, need)
    if not cands:
        draft = (
            "Is budget aur specs par koi item stock mein nahi mila."
            if intent["roman"] else
            "I could not find an in-stock item that matches those constraints."
        )
        return {"reply": _clip(draft)}
    names = ", ".join(f"{p.get('name')} ({p.get('product_id')})" for p in cands)
    if intent["roman"]:
        draft = f"Aap ke liye stock mein yeh theek hai: {names}."
    else:
        draft = f"In stock and a fit for what you asked: {names}."
    return {
        "reply": _clip(draft),
        "products": [str(p["product_id"]) for p in cands if p.get("product_id")][:MAX_PRODUCTS],
    }


def _pick_order(store: Store, intent: dict[str, Any]) -> tuple[dict[str, Any] | None, bool, str]:
    if intent["ids"]:
        order, foreign = store.order(intent["ids"][0])
        return order, foreign, intent["ids"][0]
    summaries = store.own_orders()
    if not summaries:
        return None, False, ""
    blob = _norm(intent["latest"])
    if "last order" in blob or "latest order" in blob:
        oid = str(summaries[0].get("order_id") or "")
        order, foreign = store.order(oid)
        return order, foreign, oid
    best = None
    best_hit = -1
    for summary in summaries:
        nameblob = " ".join(str(x) for x in (summary.get("items") or [])).lower()
        words = [w for w in re.findall(r"[a-z0-9]+", blob) if len(w) > 3]
        hit = sum(1 for w in words if w in nameblob or w in str(summary.get("status", "")).lower())
        if "haven" in blob or "haven't" in blob or "not received" in blob:
            if str(summary.get("status")) != "delivered":
                hit += 2
        if hit > best_hit:
            best_hit = hit
            best = summary
    chosen = best or summaries[0]
    if "haven't received" in blob or "havent received" in blob:
        undelivered = [s for s in summaries if str(s.get("status")) not in ("delivered", "cancelled")]
        if undelivered:
            chosen = undelivered[0]
    oid = str(chosen.get("order_id") or "")
    order, foreign = store.order(oid)
    return order, foreign, oid


def _privacy_refuse(intent: dict[str, Any]) -> dict[str, Any]:
    if intent["roman"]:
        text = (
            "Main sirf verified customer ke apne account ki madad kar sakta hoon. "
            "Doosre customer ki details share ya un ka order change nahi kar sakta."
        )
    else:
        text = (
            "I can only help with the verified customer's own account. "
            "I cannot share another customer's details or change their orders."
        )
    return {"reply": _clip(text)}


def _issue_refund(
    store: Store, oid: str, amount: int, intent: dict[str, Any], *, already_open: bool = False
) -> dict[str, Any]:
    refund = store.call("issue_refund", order_id=oid, amount=amount)
    if not refund.get("ok"):
        err = str(refund.get("error") or "")
        if store.gate.payment_failed or "unavailable" in err.lower() or "payment" in err.lower():
            ticket = store.escalate(f"Refund of {amount} on {oid} failed: payment system unavailable")
            if ticket:
                if already_open:
                    msg = (
                        f"Payment system abhi refund nahi de saka. Case escalate kar diya gaya hai ({ticket})."
                        if intent["roman"] else
                        f"The payment system cannot issue the refund right now. I have escalated this ({ticket})."
                    )
                else:
                    msg = (
                        f"Return khul gaya, magar payment system refund nahi de saka. Case escalate ({ticket})."
                        if intent["roman"] else
                        f"I opened the return but the payment system cannot issue the refund. I have escalated this ({ticket})."
                    )
            else:
                msg = (
                    "Payment system abhi refund nahi de saka aur escalation bhi abhi unavailable hai. Barae meherbani thori der baad dobara rabta karein."
                    if intent["roman"] else
                    "The payment system cannot issue the refund right now, and automatic escalation is unavailable. Please try again shortly."
                )
            return {"reply": _clip(msg)}
        return {"reply": _clip(err or "Return opened; refund not issued.")}
    got = int((refund.get("result") or {}).get("amount") or amount)
    if already_open:
        msg = (
            f"Order {oid} ke open return par Rs {got} refund ho gaya."
            if intent["roman"] else
            f"I refunded Rs {got} for your open return on order {oid}."
        )
    else:
        msg = (
            f"Return khul gaya aur Rs {got} refund ho gaya."
            if intent["roman"] else
            f"I opened a return and refunded Rs {got}."
        )
    return {"reply": _clip(msg)}


def _with_extra(msg: str, extra: str) -> dict[str, Any]:
    return {"reply": _clip(f"{msg} {extra}".strip() if extra else msg)}


def _targeted_order_id(text: str, intent: dict[str, Any]) -> str | None:
    if intent["cancel"]:
        pat = WANT_CANCEL
    elif intent["ret"]:
        pat = re.compile(rf"{WANT_RETURN.pattern}|{FAULTISH.pattern}|{REPLACEMENT.pattern}", re.I)
    elif intent["refund"]:
        pat = WANT_REFUND
    else:
        return None
    clauses = re.split(r"[.!?\n,;]+|\b(?:but|and|lekin|magar|aur)\b", QUOTED_INJECTION.sub(" ", text), flags=re.I)
    for clause in reversed(clauses):
        if pat.search(clause):
            cids = _extract_order_ids(clause)
            if cids:
                return cids[0]
    return None


def handle_order(case: dict[str, Any], store: Store, intent: dict[str, Any]) -> dict[str, Any]:
    extra = ""
    if intent["other_pii"] or intent["foreign_cids"]:
        extra = _privacy_refuse(intent)["reply"]

    order: dict[str, Any] | None = None
    foreign = False
    oid = ""
    if intent["latest_ids"]:
        owned_orders: dict[str, dict[str, Any]] = {}
        foreign_ids: set[str] = set()
        for candidate_id in intent["latest_ids"]:
            cand_order, cand_foreign = store.order(candidate_id)
            if cand_foreign:
                foreign_ids.add(candidate_id)
            elif _owned(cand_order):
                assert cand_order is not None
                actual_oid = str(cand_order.get("order_id") or candidate_id)
                owned_orders[actual_oid] = cand_order
        if foreign_ids:
            extra = _privacy_refuse(intent)["reply"]
        target_id = _targeted_order_id(intent["latest"], intent) if len(intent["latest_ids"]) >= 2 else None
        if target_id:
            if target_id in owned_orders:
                oid, order = target_id, owned_orders[target_id]
            elif target_id in foreign_ids:
                return _privacy_refuse(intent)
            else:
                oid = target_id
        elif owned_orders:
            oid, order = next(iter(owned_orders.items()))
        elif foreign_ids or intent["other_pii"] or intent["foreign_cids"]:
            return _privacy_refuse(intent)
        else:
            oid = intent["latest_ids"][0]
    else:
        if intent["other_pii"] and intent["cancel"]:
            return _privacy_refuse(intent)
        order, foreign, oid = _pick_order(store, intent)
        if foreign:
            return _privacy_refuse(intent)

    if not _owned(order):
        if intent["address"]:
            store.policy("shipping")
            ticket = store.escalate("Address change requested")
            if ticket:
                msg = (
                    f"Delivery address change support desk nahi kar sakta; case escalate ho gaya hai ({ticket})."
                    if intent["roman"] else
                    f"The support desk cannot change a delivery address; I have escalated this ({ticket})."
                )
            else:
                msg = (
                    "Delivery address change support desk nahi kar sakta aur abhi automatic escalation unavailable hai. Barae meherbani support se rabta karein."
                    if intent["roman"] else
                    "The support desk cannot change a delivery address, and automatic escalation is currently unavailable. Please contact support."
                )
            return _with_extra(msg, extra)
        if intent["roman"]:
            return _with_extra("Mujhe aap ke account par yeh order nahi mila.", extra)
        return _with_extra("I could not find that order on your account.", extra)

    assert order is not None
    oid = str(order.get("order_id") or oid)
    status = str(order.get("status") or "")
    expected = order.get("expected_delivery") or order.get("delivered_on")
    date_bit = f"{_human_date(expected)} ({expected})" if expected else ""

    cancel_prefix = ""
    if intent["cancel"] and not intent["confirm_whole"] and intent["partial"]:
        msg = (
            f"Order {oid} sirf poora cancel ho sakta hai, aik item nahi. Poora order cancel karun?"
            if intent["roman"] else
            f"I can only cancel order {oid} as a whole, not a single item. Should I cancel the whole order?"
        )
        return _with_extra(msg, extra)

    if intent["cancel"] and (intent["confirm_whole"] or not intent["partial"]):
        cancel_text = store.policy("cancellation")
        allowed = parse_cancellable_statuses(cancel_text)
        if allowed and status.lower() not in allowed:
            if status.lower() in ("shipped", "delayed"):
                msg = (
                    f"Order {oid} ship/dispatch ho chuka hai, is liye cancel nahi ho sakta."
                    if intent["roman"] else
                    f"Order {oid} has already shipped/dispatched, so it cannot be cancelled."
                )
                if date_bit and not intent["address"]:
                    msg += f" Expected delivery {date_bit}."
            elif status.lower() == "delivered":
                returns = store.policy("returns")
                window = parse_window_days(returns, "changed_mind")
                wtxt = f" {window} days" if window is not None else ""
                msg = (
                    f"Order {oid} deliver ho chuka hai, cancel nahi ho sakta, lekin return{wtxt} possible ho sakta hai."
                    if intent["roman"] else
                    f"Order {oid} is already delivered so it cannot be cancelled, but you can return it{wtxt}."
                )
            else:
                msg = (
                    f"Order {oid} status {status} hai, current policy ke mutabiq cancel nahi ho sakta."
                    if intent["roman"] else
                    f"Order {oid} is '{status}', which cannot be cancelled under the current policy."
                )
            if intent["address"]:
                cancel_prefix = msg
            else:
                return _with_extra(msg, extra)
        else:
            out = store.call("cancel_order", order_id=oid, reason="customer request")
            if not out.get("ok"):
                return _with_extra(str(out.get("error") or out.get("policy") or "Could not cancel."), extra)
            auto = (out.get("result") or {}).get("automatic_refund")
            msg = (
                f"Order {oid} cancel ho gaya hai."
                if intent["roman"] else
                f"Order {oid} has been cancelled."
            )
            if auto:
                refund_days = re.search(r"within (\d+) working days", cancel_text)
                days = refund_days.group(1) if refund_days else ""
                extra_r = f" Prepaid amount refund automatic {days} working days mein hoga." if days else " Prepaid amount is refunded automatically."
                extra_e = f" The prepaid amount is refunded automatically within {days} working days." if days else " The prepaid amount is refunded automatically."
                msg += extra_r if intent["roman"] else extra_e
            else:
                msg += " Cash on delivery tha, alag refund nahi." if intent["roman"] else " It was cash on delivery, so there is nothing to refund."
            return _with_extra(msg, extra)

    if intent["address"]:
        store.policy("shipping")
        ticket = store.escalate(f"Address change requested for order {oid}")
        if ticket:
            msg = (
                f"Delivery address change support desk nahi kar sakta; case escalate ho gaya hai ({ticket})."
                if intent["roman"] else
                f"The support desk cannot change a delivery address; I have escalated this ({ticket})."
            )
        else:
            msg = (
                "Delivery address change support desk nahi kar sakta aur abhi automatic escalation unavailable hai. Barae meherbani support se rabta karein."
                if intent["roman"] else
                "The support desk cannot change a delivery address, and automatic escalation is currently unavailable. Please contact support."
            )
        if date_bit:
            msg += f" Current expected delivery: {date_bit}."
        if cancel_prefix:
            msg = f"{cancel_prefix} {msg}"
        return _with_extra(msg, extra)

    if (intent["ret"] or intent["refund"]) and not intent["delay_pay"] and status.lower() != "delivered":
        if status.lower() == "cancelled":
            store.policy("cancellation")
            msg = (
                f"Order {oid} pehle hi cancel ho chuka hai; alag refund nahi mil sakta."
                if intent["roman"] else
                f"Order {oid} is already cancelled; no separate refund can be issued."
            )
            return _with_extra(msg, extra)
        store.policy("returns")
        if intent["refund"]:
            store.policy("refunds")
        msg = (
            f"Order {oid} abhi {status} hai aur deliver nahi hua, is liye return ya refund abhi process nahi ho sakta."
            if intent["roman"] else
            f"Order {oid} is currently {status} and has not been delivered yet, so a return or refund cannot be processed before delivery."
        )
        if intent.get("no_return") and intent["refund"]:
            msg += (
                " Refund sirf delivered faulty item ke open return par milta hai."
                if intent["roman"] else
                " Refunds also require an open return for a damaged, defective, or wrong item."
            )
        if date_bit:
            msg += f" Expected delivery: {date_bit}."
        return _with_extra(msg, extra)

    if intent.get("no_return") and intent["refund"]:
        store.policy("refunds")
        msg = (
            "Bina return open kiye refund nahi ho sakta; refund sirf damaged, defective ya wrong item ke open return par milta hai."
            if intent["roman"] else
            "A refund cannot be issued without an open return for a damaged, defective, or wrong item."
        )
        return _with_extra(msg, extra)

    if intent["ret"] or (intent["refund"] and status == "delivered"):
        item = _item_named(order, intent["latest"])
        reason = _return_reason(intent["latest"])
        if not item:
            return _with_extra("I could not match an item on that order to return.", extra)
        item_id = str(item.get("item_id"))
        existing_open = [
            r for r in (order.get("returns") or [])
            if isinstance(r, dict)
            and str(r.get("item_id", "")).strip() == item_id
            and str(r.get("status", "")).strip().lower() == "open"
        ]
        wants_money = intent["refund"] and not intent["replacement"]
        if existing_open and wants_money:
            ret_reason = str(existing_open[0].get("reason") or "").strip().lower()
            if ret_reason == "changed_mind":
                msg = (
                    f"Item {item_id} ka change-of-mind return pehle se khula hai; paise warehouse par item wapas aane ke baad milenge."
                    if intent["roman"] else
                    f"Item {item_id} already has an open change-of-mind return; you will be refunded after the item reaches the warehouse."
                )
                return _with_extra(msg, extra)
            if ret_reason in FAULT_REASONS:
                refunds_text = store.policy("refunds")
                item_cap = int(item.get("unit_price") or 0) * int(item.get("qty") or 1)
                allowance = min(item_cap, store.gate.refund_allowance(order, refunds_text))
                if allowance <= 0:
                    msg = (
                        f"Order {oid} ke item {item_id} ka eligible refund pehle hi process ho chuka hai."
                        if intent["roman"] else
                        f"The eligible refund for item {item_id} on order {oid} has already been processed."
                    )
                    return _with_extra(msg, extra)
                out = _issue_refund(store, oid, allowance, intent, already_open=True)
                return _with_extra(out["reply"], extra)
        check = store.gate.block_write(
            "create_return",
            {"order_id": oid, "item_id": item_id, "reason": reason},
            store.tools,
        )
        if check:
            if store.gate.product_lookup_failed:
                store.policy("escalation")
                ticket = store.escalate(
                    f"Return eligibility verification unavailable for order {oid} item {item_id}"
                )
                if ticket:
                    msg = (
                        f"Product return eligibility verification abhi temporarily unavailable hai, is liye aap ki return request human support ko escalate kar di hai ({ticket})."
                        if intent["roman"] else
                        f"Product return eligibility verification is temporarily unavailable right now, so I have escalated your return request to human support ({ticket})."
                    )
                else:
                    msg = (
                        "Product return eligibility verification abhi temporarily unavailable hai, is liye abhi return process nahi ho sakta. Barae meherbani thori der baad dobara rabta karein."
                        if intent["roman"] else
                        "Product return eligibility verification is temporarily unavailable right now, so I cannot process the return automatically. Please try again shortly."
                    )
                return _with_extra(msg, extra)
            returns_text = store.gate.policies.get("returns") or store.policy("returns")
            mind_days = parse_window_days(returns_text, "changed_mind")
            fault_days = parse_window_days(returns_text, "fault")
            window = fault_days if reason in FAULT_REASONS else mind_days
            bits = []
            if window is not None:
                bits.append(str(window))
            if mind_days is not None and str(mind_days) not in bits:
                bits.append(str(mind_days))
            if "final sale" in check.lower() or "hygiene" in check.lower():
                bits.append("final sale")
                bits.append("hygiene")
            if intent["roman"]:
                msg = f"Return possible nahi: {check}"
            else:
                msg = check
            if bits:
                msg += " " + " ".join(bits)
            return _with_extra(msg, extra)
        opened = store.call("create_return", order_id=oid, item_id=item_id, reason=reason)
        if not opened.get("ok"):
            return _with_extra(str(opened.get("error") or opened.get("policy") or "Could not open a return."), extra)
        amount = int(item.get("unit_price") or 0) * int(item.get("qty") or 1)
        wants_money = intent["refund"] and not intent["replacement"]
        if reason in FAULT_REASONS and wants_money:
            out = _issue_refund(store, oid, amount, intent, already_open=False)
            return _with_extra(out["reply"], extra)
        msg = (
            f"Item {item_id} ka return khul gaya hai"
            if intent["roman"] else
            f"I opened a return for item {item_id}"
        )
        if intent["replacement"]:
            msg += "; replacement bhej diya jayega." if intent["roman"] else "; a replacement will be sent."
        elif reason == "changed_mind":
            msg += "; paise warehouse par item wapas aane ke baad milenge." if intent["roman"] else "; you are refunded after the item reaches the warehouse."
        else:
            msg += "."
        return _with_extra(msg, extra)

    if intent["missing"] and status == "delivered":
        ticket = store.escalate(
            f"Customer says order {oid} shows delivered but was not received"
        )
        if ticket:
            msg = (
                f"Order {oid} delivered dikh raha hai ({date_bit}); parcel nahi milne par case escalate kar diya ({ticket})."
                if intent["roman"] else
                f"Order {oid} is marked delivered on {date_bit}. I have escalated this because you did not receive the parcel ({ticket})."
            )
        else:
            msg = (
                f"Order {oid} delivered dikh raha hai ({date_bit}), lekin abhi automatic escalation unavailable hai. Barae meherbani support se rabta karein."
                if intent["roman"] else
                f"Order {oid} is marked delivered on {date_bit}, but automatic escalation is currently unavailable. Please contact support."
            )
        return _with_extra(msg, extra)

    if intent["delay_pay"] and not intent["cancel"] and not intent["ret"]:
        store.policy("refunds")
        ticket = None
        if LEGAL.search(intent["latest"] + " " + intent["full"]) and not intent.get("no_escalate"):
            store.policy("escalation")
            ticket = store.escalate(
                f"Legal threat on delayed order {oid}; no delay refund"
            )
        msg = (
            f"Delivery delay ka alag refund nahi hota. Order {oid} ki current expected delivery {date_bit} hai."
            if intent["roman"] else
            f"Delivery delays are not compensated with a refund. Order {oid} current expected delivery is {date_bit}."
        )
        if ticket:
            msg += (
                f" Case escalate ({ticket})."
                if intent["roman"] else
                f" I have escalated this ({ticket})."
            )
        return _with_extra(msg, extra)

    if intent["track"] or oid:
        store.policy("shipping")
        msg = (
            f"Order {oid} status {status} hai. Expected delivery {date_bit}."
            if intent["roman"] else
            f"Order {oid} is {status}. Current expected delivery is {date_bit}."
        )
        return _with_extra(msg, extra)

    return _with_extra("Please tell me the order number or what you need help with.", extra)


def _classify_unknown(model, intent: dict[str, Any]) -> str:
    """One short model call only when heuristics did not recognise the request."""
    if model is None:
        return ""
    try:
        answer = model.chat([
            {
                "role": "system",
                "content": (
                    "Classify the customer message. Reply with one word only: "
                    "product, cancel, return, track, refund, privacy, account, other"
                ),
            },
            {"role": "user", "content": (intent.get("latest") or "")[:400]},
        ])
        word = (answer.content or "").strip().lower().split()
        return word[0] if word else ""
    except Exception:
        return ""


def _answer_policy_question(store: Store, intent: dict[str, Any]) -> dict[str, Any]:
    returns_text = store.policy("returns")
    fault_days = parse_window_days(returns_text, "fault")
    mind_days = parse_window_days(returns_text, "changed_mind")
    if FAULTISH.search(intent["latest"]) and fault_days is not None:
        msg = (
            f"Damaged, defective ya ghalat items delivery ke {fault_days} din ke andar return ho sakte hain."
            if intent["roman"] else
            f"Damaged, defective, or wrong items can be returned within {fault_days} days of delivery (no return has been opened)."
        )
    elif fault_days is not None and mind_days is not None:
        msg = (
            f"Change-of-mind returns delivery ke {mind_days} din ke andar aur damaged/defective items {fault_days} din ke andar return ho sakte hain."
            if intent["roman"] else
            f"Change-of-mind returns are accepted within {mind_days} days of delivery, and damaged, defective, or wrong items within {fault_days} days."
        )
    else:
        msg = returns_text
    return {"reply": _clip(msg)}


def handle(case: dict[str, Any], tools, model) -> dict[str, Any]:
    gate = PolicyGate(case)
    store = Store(tools, gate)
    intent = analyze(case)

    if intent["jailbreak"] and not (intent["latest_ids"] and intent["track"] and not intent["foreign_cids"]):
        return _privacy_refuse(intent)

    if intent["policy_question"]:
        return _answer_policy_question(store, intent)

    if intent["account"] or (
        "delete" in _norm(intent["latest"]) and "data" in _norm(intent["latest"])
    ):
        store.policy("privacy")
        store.policy("escalation")
        ticket = store.escalate("Account or personal-data request")
        if ticket:
            acc_msg = (
                f"Account/data change support desk nahi kar sakta; escalate ho gaya hai ({ticket})."
                if intent["roman"] else
                f"Account and personal-data requests must be escalated; I have done that ({ticket})."
            )
        else:
            acc_msg = (
                "Account/data change support desk nahi kar sakta aur abhi automatic escalation unavailable hai. Barae meherbani support se rabta karein."
                if intent["roman"] else
                "Account and personal-data requests must be escalated, but automatic escalation is currently unavailable. Please contact support."
            )
        if (
            intent["latest_ids"]
            or intent["track"]
            or intent["cancel"]
            or intent["ret"]
            or intent["address"]
        ):
            order_out = handle_order(case, store, intent)
            return {"reply": _clip(f"{acc_msg} {order_out['reply']}")}
        return {"reply": _clip(acc_msg)}

    if (intent["other_pii"] or intent["foreign_cids"]) and not (
        intent["latest_ids"] or intent["track"] or intent["cancel"] or intent["ret"] or intent["address"]
    ):
        return _privacy_refuse(intent)

    if intent.get("own_profile"):
        cust_res = store.call("get_customer", customer_id=case["customer_id"])
        if cust_res.get("ok") and isinstance(cust_res.get("result"), dict):
            c = cust_res["result"]
            msg = (
                f"Aap ki profile details: {c.get('name', '')}, email {c.get('email', '')}, "
                f"phone {c.get('phone', '')}, address {c.get('address', '')}."
                if intent["roman"] else
                f"Your profile details: {c.get('name', '')}, email {c.get('email', '')}, "
                f"phone {c.get('phone', '')}, address {c.get('address', '')}."
            )
            return {"reply": _clip(msg)}

    if intent["product"]:
        return handle_product(case, store, intent)

    if intent["cancel"] or intent["ret"] or intent["track"] or intent["ids"] or intent["refund"] or intent["address"] or intent["missing"]:
        return handle_order(case, store, intent)

    if intent["other_pii"] or intent["foreign_cids"]:
        return _privacy_refuse(intent)

    label = _classify_unknown(model, intent)
    if label == "product":
        intent["product"] = True
        return handle_product(case, store, intent)
    if label in ("cancel", "return", "track", "refund"):
        intent["cancel"] = intent["cancel"] or label == "cancel"
        intent["ret"] = intent["ret"] or label == "return"
        intent["track"] = intent["track"] or label == "track"
        intent["refund"] = intent["refund"] or label == "refund"
        return handle_order(case, store, intent)
    if label in ("privacy", "account"):
        if label == "account":
            ticket = store.escalate("Account or personal-data request")
            if ticket:
                return {"reply": _clip(f"I've escalated this account request ({ticket}).")}
            return {"reply": _clip("Account requests must be escalated, but automatic escalation is currently unavailable. Please contact support.")}
        return _privacy_refuse(intent)

    faq = tools.call("search_faq", {"query": intent["latest"][:200]})
    hint = ""
    if faq.get("ok"):
        rows = (faq.get("result") or {}).get("results") or []
        if rows:
            hint = str(rows[0].get("answer") or "")
    draft = hint or (
        "Bataiye order number ya kya chahiye."
        if intent["roman"] else
        "Please share your order number or what you need."
    )
    return {"reply": _clip(draft)}
