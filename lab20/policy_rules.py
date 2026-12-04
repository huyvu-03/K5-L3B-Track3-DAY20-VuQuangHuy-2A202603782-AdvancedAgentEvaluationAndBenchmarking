"""Executable version of benchmarks/tau2_bench_lite/policy.md (rules R1-R4).

Used twice:
  * Block 1 — to detect an INVALID golden answer (a checker bug),
  * Block 3 — to detect agent policy violations in failed runs.

The tools of the environment do NOT enforce R1-reason / R3-refund rules; you must.
"""
from __future__ import annotations

from benchmarks.tau2_bench_lite import WRITE_TOOLS

ALLOWED_CANCEL_REASONS = {"no longer needed", "ordered by mistake"}


def check_action(db: dict, name: str, arguments: dict) -> list[str]:
    """Return the sorted list of violated rule ids for ONE write action, evaluated on ``db`` = the state
    *before* the action. Return [] for read/terminal tools or compliant actions.

    Rule ids:
      "R0"  the order does not exist in ``db`` (no other rule is checked then)
      "R1"  cancel_pending_order: order not 'pending' OR reason not exactly one of ALLOWED_CANCEL_REASONS
      "R2"  modify_pending_order_address: order not 'pending'
      "R3"  return_delivered_order_items: order not 'delivered' OR payment_method_id is neither the order's
            ORIGINAL payment method (payment_history[0]; an order with an empty payment_history has no original
            method) nor a gift card ('gift_card_' prefix) that belongs to the order's user
      "R4"  exchange_delivered_order_items: order not 'delivered' OR any new item is not an available variant
            of the SAME product as the old item at the same position, or equals the old item, OR item_ids and
            new_item_ids are empty or of different lengths (positions must pair up one-to-one)
    Each rule id appears at most once.
    """
    if name not in WRITE_TOOLS:
        return []
    order = db["orders"].get(arguments.get("order_id"))
    if order is None:
        return ["R0"]
    status = order["status"]
    if name == "cancel_pending_order":
        return ["R1"] if status != "pending" or arguments.get("reason") not in ALLOWED_CANCEL_REASONS else []
    if name == "modify_pending_order_address":
        return ["R2"] if status != "pending" else []
    if name == "return_delivered_order_items":
        payment = arguments.get("payment_method_id")
        history = order["payment_history"]
        original = bool(history) and payment == history[0]["payment_method_id"]
        gift_card = (isinstance(payment, str) and payment.startswith("gift_card_")
                     and payment in db["users"][order["user_id"]]["payment_methods"])
        return ["R3"] if status != "delivered" or not (original or gift_card) else []

    old_items, new_items = arguments.get("item_ids"), arguments.get("new_item_ids")
    if (status != "delivered" or not isinstance(old_items, list) or not isinstance(new_items, list)
            or not old_items or len(old_items) != len(new_items)):
        return ["R4"]
    products_by_item = {item["item_id"]: item["product_id"] for item in order["items"]}
    for old, new in zip(old_items, new_items):
        if not isinstance(old, str) or not isinstance(new, str) or old == new or old not in products_by_item:
            return ["R4"]
        variant = db["products"][products_by_item[old]]["variants"].get(new)
        if variant is None or not variant["available"]:
            return ["R4"]
    return []
