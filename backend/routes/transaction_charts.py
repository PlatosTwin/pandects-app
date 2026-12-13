from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from flask import abort
from flask.views import MethodView
from flask_smorest import Blueprint

from backend.schemas.transaction_charts import TransactionChartResponseSchema
from backend.services.transaction_charts_service import (
    ChartStore,
    get_chart_response,
    is_agreement_uuid,
)


@dataclass(frozen=True)
class TransactionChartsDeps:
    chart_store: ChartStore
    # Metadata of one publicly eligible agreement, or None.
    agreement_metadata: Callable[[str], dict[str, object] | None]


def _text_or_none(value: object) -> str | None:
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def register_transaction_charts_routes(*, deps: TransactionChartsDeps) -> Blueprint:
    transaction_charts_blp = Blueprint(
        "transaction_charts",
        "transaction_charts",
        url_prefix="/v1/agreements",
        description="Transaction structure charts",
    )

    @transaction_charts_blp.route("/<string:agreement_uuid>/transaction-chart")
    class TransactionChartResource(MethodView):
        @transaction_charts_blp.doc(
            operationId="getAgreementTransactionChart",
            summary="Retrieve the stored transaction structure chart of an agreement",
            description=(
                "Returns the stored structure chart: entities, ownership over time, the "
                "legal steps in order and the consideration that moves. Charts are written "
                "offline and validated; this endpoint only reads them. `status` is "
                "`not_available` when the agreement has no valid stored chart."
            ),
            tags=["transaction-charts"],
        )
        @transaction_charts_blp.response(200, TransactionChartResponseSchema)
        def get(self, agreement_uuid: str) -> dict[str, object]:
            agreement_uuid = agreement_uuid.strip().lower()
            if not is_agreement_uuid(agreement_uuid):
                abort(404)
            metadata = deps.agreement_metadata(agreement_uuid)
            if metadata is None:
                abort(404)
            payload = get_chart_response(deps.chart_store, agreement_uuid=agreement_uuid)
            payload["agreement"] = {
                "target": _text_or_none(metadata.get("target")),
                "acquirer": _text_or_none(metadata.get("acquirer")),
                "filing_date": _text_or_none(metadata.get("filing_date")),
                "deal_type": _text_or_none(metadata.get("deal_type")),
            }
            return payload

    return transaction_charts_blp


__all__ = ["TransactionChartsDeps", "register_transaction_charts_routes"]
