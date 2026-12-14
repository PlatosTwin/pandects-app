"""Review contracts: one per judgment step. See `etl.agent.review.base`."""

from etl.agent.review.base import Contract
from etl.agent.review.page_labels import CONTRACT as PAGE_LABELS
from etl.agent.review.taxonomy import CONTRACT as TAXONOMY

CONTRACTS: dict[str, Contract] = {contract.name: contract for contract in (PAGE_LABELS, TAXONOMY)}

__all__ = ["CONTRACTS", "Contract"]
