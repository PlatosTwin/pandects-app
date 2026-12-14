from __future__ import annotations

from marshmallow import Schema, fields


class TransactionChartAgreementSchema(Schema):
    target = fields.Str(allow_none=True)
    acquirer = fields.Str(allow_none=True)
    filing_date = fields.Str(allow_none=True)
    deal_type = fields.Str(allow_none=True)


class TransactionChartResponseSchema(Schema):
    agreement_uuid = fields.Str(required=True)
    # "ok" carries a validated chart; "not_available" carries none.
    status = fields.Str(required=True)
    # The chart format is defined and validated by
    # backend/services/transaction_chart_schema.py (schema version 2).
    chart = fields.Dict(allow_none=True)
    agreement = fields.Nested(TransactionChartAgreementSchema, required=True)
    # True when a signed-out request got a preview of the chart.
    is_redacted = fields.Bool(required=True)
    # How many steps the preview leaves out.
    hidden_steps = fields.Int(required=True)


__all__ = ["TransactionChartResponseSchema"]
