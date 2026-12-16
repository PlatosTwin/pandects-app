"""Review contracts: one per judgment step. See `etl.agent.review.base`."""

from etl.agent.review.base import Contract
from etl.agent.review.deal_details import CONTRACT as DEAL_DETAILS
from etl.agent.review.duplicates import CONTRACT as DUPLICATES
from etl.agent.review.metadata import CONTRACT as METADATA
from etl.agent.review.page_labels import CONTRACT as PAGE_LABELS
from etl.agent.review.taxonomy import CONTRACT as TAXONOMY
from etl.agent.review.validity import CONTRACT as VALIDITY
from etl.agent.review.xml_repair import CONTRACT as XML_REPAIR

# In pipeline order.
CONTRACTS: dict[str, Contract] = {
    contract.name: contract
    for contract in (VALIDITY, DUPLICATES, PAGE_LABELS, XML_REPAIR, TAXONOMY, METADATA, DEAL_DETAILS)
}

__all__ = ["CONTRACTS", "Contract"]
