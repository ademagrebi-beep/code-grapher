"""Core domain logic."""
import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class Account:
    """A bank account."""

    owner: str
    balance: int = 0

    def deposit(self, amount: int) -> int:
        if amount <= 0:
            raise ValueError("amount must be positive")
        self.balance += amount
        return self.balance

    async def audit(self) -> None:
        log.info("audit %s", self.owner)


def transfer(src: Account, dst: Account, amount: int) -> None:
    def check():
        return src.balance >= amount

    if not check():
        raise ValueError("insufficient funds")
    src.balance -= amount
    dst.deposit(amount)
