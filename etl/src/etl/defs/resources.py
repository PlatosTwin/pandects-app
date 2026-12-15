"""Dagster resource definitions for the ETL pipeline.

This module defines the configurable resources used throughout the ETL pipeline,
including database connections, ML models, and pipeline configuration.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false

import logging
import os
from enum import Enum
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin

import dagster as dg
import yaml
from pydantic import PrivateAttr
from typing_extensions import override
from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL, Engine
from sqlalchemy.exc import DisconnectionError

from etl.utils import billed
from etl.utils.schema_guards import validate_schema_name
from etl.models.page_classifier_revamp.inference import ClassifierInference
from etl.models.page_classifier_revamp.inference import ReviewModelInference
from etl.models.ner.ner_inference import NERInference
from etl.models.ner.ner_constants import NER_CKPT_PATH, NER_LABEL_LIST, NER_REVIEW_THRESHOLD
from etl.models.page_classifier_revamp.page_classifier_constants import (
    CLASSIFIER_CRF_PATH,
    CLASSIFIER_REVIEW_MODEL_PATH,
)
from etl.models.taxonomy.ml.inference import TaxonomyInference
from etl.models.taxonomy.ml.taxonomy_constants import (
    TAXONOMY_CKPT_PATH,
    TAXONOMY_TITLE_RULES_PATH,
    TAXONOMY_VECTORIZER_PATH,
)

PIPELINE_CONFIG_FILENAME = "pipeline_config.yaml"

_READ_ONLY_SESSION_KEY = "etl_read_only_session"

logger = logging.getLogger(__name__)

ALLOWED_DB_HOSTS_SETTING = "ETL_ALLOWED_DB_HOSTS"
_LOCAL_DB_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# Fly private-network names reach the production database, so no setting allows them.
_REFUSED_DB_HOST_SUFFIXES = (".flycast", ".internal")


def _host_key(host: str) -> str:
    return host.strip().strip("[]").rstrip(".").strip().lower()


def check_db_host(host: str) -> None:
    """Raise ValueError unless the ETL may connect to this database host.

    The ETL writes to a local database only; production is refreshed by a restore.
    A host other than localhost, 127.0.0.1 or ::1 must be listed in ETL_ALLOWED_DB_HOSTS
    (comma-separated). Names ending in .flycast or .internal are always refused.
    """
    name = _host_key(host)
    if name.endswith(_REFUSED_DB_HOST_SUFFIXES):
        raise ValueError(f"Refusing database host {host!r}: it is on the Fly private network.")
    if name in _LOCAL_DB_HOSTS:
        return
    allowed = {
        _host_key(entry)
        for entry in os.environ.get(ALLOWED_DB_HOSTS_SETTING, "").split(",")
        if entry.strip()
    }
    if name not in allowed:
        raise ValueError(
            f"Refusing database host {host!r}: it is not local. "
            + f"List it in {ALLOWED_DB_HOSTS_SETTING} to allow it."
        )


class PreProcessingMode(Enum):
    """Pre-processing execution modes."""

    FROM_SCRATCH = "from_scratch"
    CLEANUP = "cleanup"


class QueueRunMode(Enum):
    """Execution mode for queue-draining assets."""

    SINGLE_BATCH = "single_batch"
    DRAIN = "drain"


class TxMetadataMode(Enum):
    """Transaction metadata enrichment mode: offline (document-only) or web_search."""

    OFFLINE = "offline"
    WEB_SEARCH = "web_search"


class TaxonomyMode(Enum):
    """Taxonomy asset execution mode."""

    LLM = "llm"
    ML = "ml"
    GOLD_BACKFILL = "gold_backfill"


class EmbedTarget(Enum):
    """Section embedding target: agreement batch or specific section-standard-id batch."""

    AGREEMENT = "agreement"
    SECTION = "section"


class AIRepairAttemptPriority(Enum):
    """Ordering for AI-repair agreement selection."""

    NOT_ATTEMPTED_FIRST = "not_attempted_first"
    ATTEMPTED_FIRST = "attempted_first"


class PipelineConfig(dg.ConfigurableResource[object]):
    """Configuration for pre-processing mode and batching behavior."""

    pre_processing_mode: PreProcessingMode = PreProcessingMode.FROM_SCRATCH
    queue_run_mode: QueueRunMode = QueueRunMode.SINGLE_BATCH
    refresh: bool = True  # run end-of-job gating + summary refresh for terminal assets
    resume_openai_batches: bool = True  # resume matching in-flight OpenAI batches when possible
    xml_enable_llm_verification: bool = False  # gate XML LLM verification route; hard rules still run when disabled
    allow_billed_providers: bool = False  # the one switch for OpenAI, Anthropic, Voyage and DeepSeek clients (etl.utils.billed)
    resume_logical_runs: bool = True  # resume unfinished logical runs for managed ingest jobs
    force_new_logical_run: bool = False  # bypass unfinished logical run and start a fresh managed ingest run
    tagging_agreement_batch_size: int = 500  # used in tagging_asset
    pre_processing_agreement_batch_size: int = 5  # used in pre_processing_asset
    xml_agreement_batch_size: int = 10  # used across XML + AI-repair cycle assets
    ai_repair_page_budget: int = 0  # when > 0, ai_repair_enqueue selects by page budget instead of agreement count
    ai_repair_attempt_priority: AIRepairAttemptPriority = AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST
    taxonomy_agreement_batch_size: int = 50  # used in taxonomy_asset
    enable_section_taxonomy: bool = True  # managed ingest: run section taxonomy LLM stage when true
    taxonomy_mode: TaxonomyMode = TaxonomyMode.LLM  # llm | ml | gold_backfill
    taxonomy_section_title_regex: str | None = None  # optional REGEXP filter for taxonomy prediction modes
    taxonomy_llm_model: str = "gpt-5.4-mini"  # used in taxonomy_asset llm mode
    taxonomy_llm_sections_per_request: int = 5  # sections bundled into each LLM request within a batch
    tax_module_agreement_batch_size: int = 25  # used in tax_module assets
    enable_tax_taxonomy: bool = False  # every job's tax module stage runs only when true
    tax_module_llm_model: str = "gpt-5.4-mini"  # used in tax_module_asset
    tax_module_llm_clauses_per_request: int = 5  # clauses bundled into each LLM request within a batch
    tax_module_relabel_on_model_change: bool = False  # send again (billed) agreements labeled by another tax_module_llm_model
    tx_metadata_agreement_batch_size: int = 10  # used in tx_metadata_asset
    tx_metadata_mode: TxMetadataMode = TxMetadataMode.OFFLINE  # offline | web_search
    tx_metadata_web_search_verify_recent_pending: bool = False  # regular_ingest: end-of-job web-search sweep over recent pending deals (expensive)
    embed_agreement_batch_size: int = 10  # used in 11_embed_sections when embed_target=agreement
    embed_focus_section: str = ""  # section_standard_id value when embed_target=section
    embed_focus_section_batch_size: int = 100  # used in 11_embed_sections when embed_target=section
    embed_target: EmbedTarget = EmbedTarget.SECTION  # agreement | section
    staging_target_date: str = ""  # yyyy-mm-dd: staging asset ingests through and including this date
    staging_rate_limit_max_requests: int = 10  # used in staging_asset alt flow
    staging_rate_limit_window_seconds: float = 1.025  # used in staging_asset alt flow
    staging_max_workers: int = 8  # used in staging_asset alt flow
    staging_use_keyword_filter: bool = True  # used in staging_asset alt flow

    @override
    def setup_for_execution(self, context: dg.InitResourceContext) -> None:
        """Pass the billed-provider switch of this run's config to `etl.utils.billed`."""
        _ = context
        billed.configure(self.allow_billed_providers)

    @override
    def teardown_after_execution(self, context: dg.InitResourceContext) -> None:
        """Forget the switch, so one run's value never carries into later work in this process."""
        _ = context
        billed.reset()

    def is_pre_processing_cleanup_mode(self) -> bool:
        """Check if pre-processing should run in cleanup mode."""
        return self.pre_processing_mode == PreProcessingMode.CLEANUP

    def runs_single_batch(self) -> bool:
        """Check if queue-draining assets should stop after one batch."""
        return self.queue_run_mode == QueueRunMode.SINGLE_BATCH

    def require_single_batch(self, asset_name: str) -> None:
        """Raise unless queue-draining assets stop after one batch."""
        if not self.runs_single_batch():
            raise ValueError(
                f"{asset_name} requires pipeline_config.queue_run_mode='single_batch'."
            )


class DBResource(dg.ConfigurableResource[object]):
    """Database connection resource."""

    host: str
    port: str
    user: str
    password: str
    database: str

    _engine: Engine | None = PrivateAttr(default=None)

    def get_engine(self) -> Engine:
        """Return this resource's SQLAlchemy engine, created on the first call.

        Raises ValueError when the database name is not a plain SQL name (callers put it
        into SQL text as the schema), or when check_db_host refuses the host.
        """
        if self._engine is None:
            _ = validate_schema_name(self.database)
            check_db_host(self.host)
            # WARNING so that the target shows with default logging settings.
            logger.warning("ETL database: %s:%s/%s", self.host, self.port, self.database)
            url = URL.create(
                "mariadb+mysqldb",
                username=self.user,
                password=self.password,
                host=self.host,
                port=int(self.port),
                database=self.database,
            )
            self._engine = create_engine(
                url,
                pool_pre_ping=True,
                pool_recycle=3600,
            )
            _restore_read_write_after_read_only_sessions(self._engine)
        return self._engine

    @override
    def teardown_after_execution(self, context: dg.InitResourceContext) -> None:
        """Close the pooled connections when Dagster releases the resource."""
        _ = context
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None


def _restore_read_write_after_read_only_sessions(engine: Engine) -> None:
    """Undo `SET SESSION TRANSACTION READ ONLY` before a pooled connection is reused.

    Read-only etl.agent commands set that on their connection. The engine is
    shared, so without this a later write in the same process could get the
    read-only connection and fail with MariaDB error 1792.
    """

    @event.listens_for(engine, "before_cursor_execute")
    def _mark_read_only(  # pyright: ignore[reportUnusedFunction]
        conn: Any, cursor: Any, statement: str, parameters: Any, context: Any, executemany: bool
    ) -> None:
        _ = (cursor, parameters, context, executemany)
        if " ".join(statement.split()).upper().startswith("SET SESSION TRANSACTION READ ONLY"):
            conn.info[_READ_ONLY_SESSION_KEY] = True

    @event.listens_for(engine, "checkout")
    def _reset_read_only(  # pyright: ignore[reportUnusedFunction]
        dbapi_connection: Any, connection_record: Any, connection_proxy: Any
    ) -> None:
        _ = connection_proxy
        if not connection_record.info.get(_READ_ONLY_SESSION_KEY):
            return
        try:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("SET SESSION TRANSACTION READ WRITE")
            finally:
                cursor.close()
        except Exception as exc:
            # The pool drops this connection and checks out another one.
            raise DisconnectionError("could not restore READ WRITE on a pooled connection") from exc
        connection_record.info.pop(_READ_ONLY_SESSION_KEY, None)


class ClassifierModel(dg.ConfigurableResource[object]):
    """Resource for the page classification model."""

    _inf: ClassifierInference | None = PrivateAttr(default=None)

    def model(self):
        if self._inf is None:
            self._inf = ClassifierInference(
                model_path=CLASSIFIER_CRF_PATH,
            )
        return self._inf


class ReviewModel(dg.ConfigurableResource[object]):
    """Resource for the agreement review model."""

    _inf: ReviewModelInference | None = PrivateAttr(default=None)

    def model(
        self,
        *,
        page_classifier: ClassifierInference | None = None,
    ) -> ReviewModelInference:
        if self._inf is None:
            self._inf = ReviewModelInference(
                model_path=CLASSIFIER_REVIEW_MODEL_PATH,
                page_classifier=page_classifier,
            )
        elif page_classifier is not None and self._inf.page_classifier is None:
            self._inf.attach_page_classifier(page_classifier)
        return self._inf


class TaggingModel(dg.ConfigurableResource[object]):
    """Resource for the NER tagging model."""

    _inf: NERInference | None = PrivateAttr(default=None)

    def model(self) -> NERInference:
        """Load and return the NER tagging model."""
        if self._inf is None:
            self._inf = NERInference(
                ckpt_path=NER_CKPT_PATH,
                label_list=NER_LABEL_LIST,
                review_threshold=NER_REVIEW_THRESHOLD,
            )
        return self._inf


class TaxonomyModel(dg.ConfigurableResource[object]):
    """Resource for section taxonomy classification."""

    _inf: TaxonomyInference | None = PrivateAttr(default=None)

    def model(self) -> TaxonomyInference:
        if self._inf is None:
            ckpt_path = Path(TAXONOMY_CKPT_PATH)
            if not ckpt_path.exists():
                raise RuntimeError(
                    f"Taxonomy checkpoint not found at {ckpt_path}."
                )
            self._inf = TaxonomyInference(
                ckpt_path=TAXONOMY_CKPT_PATH,
                label_list=None,
                mode=None,
                vectorizer_path=TAXONOMY_VECTORIZER_PATH,
                title_rules_path=TAXONOMY_TITLE_RULES_PATH,
            )
        return self._inf


def _parse_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value in (0, 1):
            return bool(value)
        raise ValueError(f"{field_name} must be boolean-like (0/1), got {value!r}.")
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off"}:
            return False
    raise ValueError(f"{field_name} must be a boolean value, got {value!r}.")


def _load_yaml_config() -> dict[str, Any]:
    """Load pipeline configuration from YAML file.

    Returns:
        Dictionary with config values from YAML, or empty dict if file not found.
    """
    config_path = (
        Path(__file__).parent.parent.parent.parent
        / "configs"
        / PIPELINE_CONFIG_FILENAME
    )
    if not config_path.exists():
        return {}
    
    try:
        with config_path.open() as f:
            yaml_data: Any = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Failed to load ETL pipeline config at {config_path}: {exc}") from exc

    if yaml_data is None:
        return {}
    if not isinstance(yaml_data, dict):
        raise ValueError(f"{PIPELINE_CONFIG_FILENAME} root must be a mapping.")

    resources = yaml_data.get("resources")
    if resources is None:
        return {}
    if not isinstance(resources, dict):
        raise ValueError(
            f"{PIPELINE_CONFIG_FILENAME} field 'resources' must be a mapping."
        )

    pipeline_config = resources.get("pipeline_config")
    if pipeline_config is None:
        return {}
    if not isinstance(pipeline_config, dict):
        raise ValueError(
            f"{PIPELINE_CONFIG_FILENAME} field 'resources.pipeline_config' must be a mapping."
        )

    config = pipeline_config.get("config")
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(
            f"{PIPELINE_CONFIG_FILENAME} field 'resources.pipeline_config.config' must be a mapping."
        )

    return config


def _coerce_pipeline_config_value(*, field_name: str, annotation: Any, raw: Any) -> Any:
    """Coerce a YAML value to the type declared on the PipelineConfig field."""
    origin = get_origin(annotation)
    if origin is Union or origin is UnionType:
        non_none_args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if non_none_args == [str]:
            return None if raw is None else str(raw).strip() or None
        raise ValueError(
            f"PipelineConfig field {field_name!r} has unsupported union type {annotation!r}; extend _coerce_pipeline_config_value."
        )
    if annotation is bool:
        return _parse_bool(raw, field_name=field_name)
    if annotation is int:
        return int(raw)
    if annotation is float:
        return float(raw)
    if annotation is str:
        return str(raw).strip()
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return annotation(str(raw).lower())
    raise ValueError(
        f"PipelineConfig field {field_name!r} has unsupported type {annotation!r}; extend _coerce_pipeline_config_value."
    )


def load_pipeline_config(**overrides: Any) -> PipelineConfig:
    """Build a PipelineConfig from etl/configs/pipeline_config.yaml plus overrides.

    The YAML holds enum values (`from_scratch`); overrides are Python values
    (`QueueRunMode.DRAIN`, `False`, `10`). Code that runs outside a Dagster
    run (the `etl.agent` commands) uses this instead of a `-c` config file.
    """
    yaml_config = _load_yaml_config()

    # The allowlist and per-field parsing both derive from PipelineConfig's own
    # field definitions, so adding a field to the class is the whole change.
    pipeline_config_fields = PipelineConfig.model_fields
    unknown_keys = sorted(set(yaml_config) - set(pipeline_config_fields))
    if unknown_keys:
        raise ValueError(
            "Unknown keys in resources.pipeline_config.config: "
            + ", ".join(unknown_keys)
        )
    unknown_overrides = sorted(set(overrides) - set(pipeline_config_fields))
    if unknown_overrides:
        raise ValueError(
            "Unknown PipelineConfig overrides: " + ", ".join(unknown_overrides)
        )

    pipeline_config_kwargs: dict[str, Any] = {
        key: _coerce_pipeline_config_value(
            field_name=key,
            annotation=pipeline_config_fields[key].annotation,
            raw=raw,
        )
        for key, raw in yaml_config.items()
    }
    pipeline_config_kwargs.update(overrides)
    return PipelineConfig(**pipeline_config_kwargs)  # type: ignore


def get_resources() -> dict[str, object]:
    """Get the base resource configuration for the pipeline.

    Loads defaults from etl/configs/pipeline_config.yaml if available.
    Values can still be overridden via Dagster's -c flag at runtime.

    Returns:
        Dictionary containing all resource definitions.
    """
    return {
        "db": DBResource(
            user=dg.EnvVar("MARIADB_USER"),
            password=dg.EnvVar("MARIADB_PASSWORD"),
            host=dg.EnvVar("MARIADB_HOST"),
            port=dg.EnvVar("MARIADB_PORT"),
            database=dg.EnvVar("MARIADB_DATABASE"),
        ),
        "classifier_model": ClassifierModel(),
        "review_model": ReviewModel(),
        "tagging_model": TaggingModel(),
        "taxonomy_model": TaxonomyModel(),
        "pipeline_config": load_pipeline_config(),
    }
