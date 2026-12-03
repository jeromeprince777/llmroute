"""Initial benchmark and routing trace persistence schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-03
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "benchmark_runs",
        sa.Column("run_id", sa.String(length=64), primary_key=True),
        sa.Column("suite_id", sa.String(length=128), nullable=False),
        sa.Column("dataset_version", sa.String(length=64), nullable=False),
        sa.Column("model_id", sa.String(length=128), nullable=False),
        sa.Column("deployment_id", sa.String(length=128), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("result_mode", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("overall_score", sa.Float(), nullable=True),
        sa.Column("reliability_rate", sa.Float(), nullable=True),
        sa.Column("median_latency_ms", sa.Float(), nullable=True),
        sa.Column("p95_latency_ms", sa.Float(), nullable=True),
        sa.Column("total_estimated_cost_usd", sa.Float(), nullable=False),
        sa.Column("total_reported_cost_usd", sa.Float(), nullable=True),
        sa.Column("sample_size", sa.Integer(), nullable=False),
        sa.Column("repetitions", sa.Integer(), nullable=False),
        sa.Column("timeout_seconds", sa.Float(), nullable=False),
        sa.Column("report_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_benchmark_runs_suite_id", "benchmark_runs", ["suite_id"])
    op.create_index("ix_benchmark_runs_model_id", "benchmark_runs", ["model_id"])
    op.create_index("ix_benchmark_runs_deployment_id", "benchmark_runs", ["deployment_id"])
    op.create_index("ix_benchmark_runs_status", "benchmark_runs", ["status"])
    op.create_index("ix_benchmark_runs_created_at", "benchmark_runs", ["created_at"])

    op.create_table(
        "benchmark_probes",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "run_id",
            sa.String(length=64),
            sa.ForeignKey("benchmark_runs.run_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("case_id", sa.String(length=128), nullable=False),
        sa.Column("repetition", sa.Integer(), nullable=False),
        sa.Column("capability", sa.String(length=64), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("evaluation_method", sa.String(length=64), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("estimated_cost_usd", sa.Float(), nullable=False),
        sa.Column("reported_cost_usd", sa.Float(), nullable=True),
        sa.Column("cost_source", sa.String(length=32), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
    )
    op.create_index("ix_benchmark_probes_run_id", "benchmark_probes", ["run_id"])

    op.create_table(
        "routing_traces",
        sa.Column("trace_id", sa.String(length=64), primary_key=True),
        sa.Column("policy_name", sa.String(length=128), nullable=False),
        sa.Column("strategy", sa.String(length=64), nullable=False),
        sa.Column("selected_deployment_id", sa.String(length=128), nullable=True),
        sa.Column("selected_model_id", sa.String(length=128), nullable=True),
        sa.Column("selected_provider", sa.String(length=64), nullable=True),
        sa.Column("selection_reason", sa.Text(), nullable=False),
        sa.Column("trace_json", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_routing_traces_policy_name", "routing_traces", ["policy_name"])
    op.create_index("ix_routing_traces_created_at", "routing_traces", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_routing_traces_created_at", table_name="routing_traces")
    op.drop_index("ix_routing_traces_policy_name", table_name="routing_traces")
    op.drop_table("routing_traces")
    op.drop_index("ix_benchmark_probes_run_id", table_name="benchmark_probes")
    op.drop_table("benchmark_probes")
    op.drop_index("ix_benchmark_runs_created_at", table_name="benchmark_runs")
    op.drop_index("ix_benchmark_runs_status", table_name="benchmark_runs")
    op.drop_index("ix_benchmark_runs_deployment_id", table_name="benchmark_runs")
    op.drop_index("ix_benchmark_runs_model_id", table_name="benchmark_runs")
    op.drop_index("ix_benchmark_runs_suite_id", table_name="benchmark_runs")
    op.drop_table("benchmark_runs")
