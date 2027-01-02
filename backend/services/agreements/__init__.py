"""Query orchestration for the agreements domain.

Routes in ``backend/routes/agreements`` and the MCP handlers both build their
payloads here, so the agreement metadata projection, the search plans, and the
summary/trend payloads exist exactly once. Import from the module that owns a
name: ``metadata``, ``listing``, ``search``, ``reads``, ``summaries``, ``trends``
or ``filter_options``.
"""
