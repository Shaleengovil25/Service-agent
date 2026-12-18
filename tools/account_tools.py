import json
import random
import time
from pathlib import Path

from tools.exceptions import CustomerNotFound, UpstreamTimeout


ACCOUNTS_PATH = Path(__file__).resolve().parent.parent / "data" / "accounts.json"


def get_account_state(customer_id: str) -> dict:
    """Read the supplied account database through the simulated service."""
    time.sleep(0.4)

    if random.random() < 1 / 12:
        raise UpstreamTimeout("Account service timed out.")

    with ACCOUNTS_PATH.open(encoding="utf-8") as file:
        accounts = json.load(file)

    if customer_id not in accounts:
        raise CustomerNotFound("Unknown customer ID.")

    record = accounts[customer_id]
    if not isinstance(record, dict) or record.get("customer_id") != customer_id:
        raise RuntimeError("Invalid account record.")

    return record
