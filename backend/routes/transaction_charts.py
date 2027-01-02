from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from flask import Response, abort
from flask.views import MethodView
from flask_smorest import Blueprint

from backend.schemas.transaction_charts import TransactionChartResponseSchema
from backend.services.transaction_charts_service import (
    ChartStore,
    get_chart_response,
    is_agreement_uuid,
    preview_chart,
)


@dataclass(frozen=True)
class TransactionChartsDeps:
    chart_store: ChartStore
    # Metadata of one publicly eligible agreement, or None.
    agreement_metadata: Callable[[str], dict[str, object] | None]
    # True when the request comes from a signed-in user.
    is_authenticated: Callable[[], bool]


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
                "`not_available` when the agreement has no valid stored chart. A "
                "signed-out request gets a preview: the structure type, the features and the first step. "
                "`is_redacted` is then true and `hidden_steps` counts the steps left out."
            ),
            tags=["transaction-charts"],
        )
        @transaction_charts_blp.response(200, TransactionChartResponseSchema)
        def get(self, agreement_uuid: str) -> dict[str, object]:
            agreement_uuid = agreement_uuid.strip().lower()
            if not is_agreement_uuid(agreement_uuid):
                abort(404, description="No agreement has this agreement_uuid.")
            metadata = deps.agreement_metadata(agreement_uuid)
            if metadata is None:
                abort(404, description="No agreement has this agreement_uuid.")
            payload = get_chart_response(deps.chart_store, agreement_uuid=agreement_uuid)
            payload["is_redacted"] = False
            payload["hidden_steps"] = 0
            chart = payload.get("chart")
            if isinstance(chart, dict) and not deps.is_authenticated():
                payload["chart"], payload["hidden_steps"] = preview_chart(chart)
                payload["is_redacted"] = True
            payload["agreement"] = {
                "target": _text_or_none(metadata.get("target")),
                "acquirer": _text_or_none(metadata.get("acquirer")),
                "filing_date": _text_or_none(metadata.get("filing_date")),
                "deal_type": _text_or_none(metadata.get("deal_type")),
            }
            return payload

    @transaction_charts_blp.after_request
    def _no_shared_cache(response: Response) -> Response:
        # The body depends on who asks, so no shared cache may keep it.
        response.headers["Cache-Control"] = "private, no-cache"
        response.vary.update(["Cookie", "Authorization", "X-API-Key"])
        return response

    return transaction_charts_blp


__all__ = ["TransactionChartsDeps", "register_transaction_charts_routes"]
