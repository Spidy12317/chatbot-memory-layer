from dataclasses import dataclass


@dataclass(frozen=True)
class Caller:
    tenant_id: str
    user_id: str
