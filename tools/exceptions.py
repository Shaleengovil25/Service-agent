class CustomerNotFound(LookupError):
    """Customer ID does not exist."""


class UpstreamTimeout(TimeoutError):
    """Transient failure of the account service."""


class InvalidCategory(ValueError):
    """Service request category is not in the routing policy."""


class RoutingPolicyError(RuntimeError):
    """Routing policy is missing, inconsistent or cannot be parsed."""
