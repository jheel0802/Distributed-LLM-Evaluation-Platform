"""run progress, cancellation, and reproducibility metadata"""
from alembic import op
import sqlalchemy as sa

revision = "20260809_01"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("evaluation_runs", sa.Column("queue_job_id", sa.String(64), nullable=True))
    op.add_column("evaluation_runs", sa.Column("total_cases", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("evaluation_runs", sa.Column("completed_cases", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("evaluation_runs", sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("evaluation_runs", sa.Column("dataset_fingerprint", sa.String(64), nullable=True))
    op.add_column("evaluation_runs", sa.Column("reproducibility", sa.JSON(), nullable=False, server_default="{}"))
    op.create_index("ix_evaluation_runs_queue_job_id", "evaluation_runs", ["queue_job_id"])


def downgrade() -> None:
    op.drop_index("ix_evaluation_runs_queue_job_id", table_name="evaluation_runs")
    for column in ("reproducibility", "dataset_fingerprint", "cancel_requested", "completed_cases", "total_cases", "queue_job_id"):
        op.drop_column("evaluation_runs", column)
