import time

from tools.account_tools import get_account_state
from tools.service_tools import raise_service_request

from tools.exceptions import (
    CustomerNotFound,
    UpstreamTimeout,
    InvalidCategory
)

from agent.schemas import AgentPlan


class ToolExecutor:

    def __init__(
        self,
        max_attempts: int = 3,
        retry_delay: float = 0.2
    ):

        if max_attempts < 1:
            raise ValueError(
                "max_attempts must be positive."
            )

        self.max_attempts = max_attempts
        self.retry_delay = retry_delay

    def fetch_account(self, customer_id: str) -> dict:

        trace = []

        for attempt in range(
            1,
            self.max_attempts + 1
        ):

            start = time.perf_counter()

            try:

                account = get_account_state(
                    customer_id
                )

                trace.append({
                    "tool": "get_account_state",
                    "attempt": attempt,
                    "status": "success",
                    "latency_ms": (
                        time.perf_counter() - start
                    ) * 1000
                })

                return {
                    "status": "success",
                    "data": account,
                    "trace": trace
                }

            except CustomerNotFound as exc:

                trace.append({
                    "tool": "get_account_state",
                    "attempt": attempt,
                    "status": "customer_not_found",
                    "error": str(exc),
                    "latency_ms": (
                        time.perf_counter() - start
                    ) * 1000
                })

                return {
                    "status": "customer_not_found",
                    "data": None,
                    "trace": trace
                }

            except UpstreamTimeout as exc:

                trace.append({
                    "tool": "get_account_state",
                    "attempt": attempt,
                    "status": "timeout",
                    "error": str(exc),
                    "latency_ms": (
                        time.perf_counter() - start
                    ) * 1000
                })

                if attempt < self.max_attempts:

                    time.sleep(
                        self.retry_delay
                        * (2 ** (attempt - 1))
                    )

        return {
            "status": "tool_error",
            "data": None,
            "trace": trace
        }

    def execute_service_request(
        self,
        customer_id: str,
        plan: AgentPlan
    ) -> dict:

        if plan.action != "raise_service_request":

            return {
                "status": "success",
                "data": None,
                "trace": []
            }

        if plan.category is None or plan.summary is None:
            raise ValueError(
                "Service request action requires a "
                "category and summary."
            )

        start = time.perf_counter()

        try:

            result = raise_service_request(
                customer_id=customer_id,
                category=plan.category,
                summary=plan.summary
            )

            return {
                "status": "success",
                "data": result,
                "trace": [{
                    "tool": "raise_service_request",
                    "status": "success",
                    "attempt": 1,
                    "latency_ms": (
                        time.perf_counter() - start
                    ) * 1000
                }]
            }

        except InvalidCategory as exc:

            return {
                "status": "tool_error",
                "data": None,
                "trace": [{
                    "tool": "raise_service_request",
                    "status": "invalid_category",
                    "error": str(exc),
                    "attempt": 1,
                    "latency_ms": (
                        time.perf_counter() - start
                    ) * 1000
                }]
            }