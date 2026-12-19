"""phase4_3_amendments_and_reviews

Revision ID: c2d3e4f5a6b7
Revises: b1c2d3e4f5a6
Create Date: 2026-12-15 17:05:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c2d3e4f5a6b7'
down_revision: Union[str, Sequence[str], None] = 'b1c2d3e4f5a6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add Phase 4.3 package mode/archive outcomes, run revisions, and review_events."""
    with op.batch_alter_table('tender_packages', schema=None) as batch_op:
        batch_op.add_column(sa.Column('default_mode', sa.String(length=32), nullable=False, server_default='quick'))
        batch_op.add_column(sa.Column('archive_outcomes', sa.Text(), nullable=True))

    with op.batch_alter_table('run_records', schema=None) as batch_op:
        batch_op.add_column(sa.Column('parent_run_id', sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column('revision_number', sa.Integer(), nullable=False, server_default='1'))
        batch_op.add_column(sa.Column('as_of_date', sa.String(length=32), nullable=True))

    op.create_table(
        'review_events',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('package_id', sa.String(length=32), nullable=False),
        sa.Column('run_id', sa.String(length=32), nullable=False),
        sa.Column('target_key', sa.String(length=256), nullable=False),
        sa.Column('action', sa.String(length=64), nullable=False),
        sa.Column('selected_candidate_id', sa.String(length=128), nullable=True),
        sa.Column('selected_relation_id', sa.String(length=128), nullable=True),
        sa.Column('prior_interpretation', sa.Text(), nullable=True),
        sa.Column('new_interpretation', sa.Text(), nullable=True),
        sa.Column('rationale', sa.Text(), nullable=True),
        sa.Column('actor_label', sa.String(length=128), nullable=False),
        sa.Column('base_fingerprint', sa.String(length=64), nullable=True),
        sa.Column('report_revision', sa.Integer(), nullable=False),
        sa.Column('idempotency_key', sa.String(length=128), nullable=True),
        sa.Column('created_at', sa.String(length=32), nullable=False),
        sa.ForeignKeyConstraint(['package_id'], ['tender_packages.id']),
        sa.ForeignKeyConstraint(['run_id'], ['run_records.id']),
        sa.PrimaryKeyConstraint('id'),
    )
    with op.batch_alter_table('review_events', schema=None) as batch_op:
        batch_op.create_index('ix_review_events_package_id', ['package_id'], unique=False)
        batch_op.create_index('ix_review_events_run_id', ['run_id'], unique=False)
        batch_op.create_index(
            'ix_review_events_idempotency',
            ['package_id', 'run_id', 'idempotency_key'],
            unique=True,
            sqlite_where=sa.text('idempotency_key IS NOT NULL'),
        )


def downgrade() -> None:
    """Revert Phase 4.3 schema additions."""
    with op.batch_alter_table('review_events', schema=None) as batch_op:
        batch_op.drop_index('ix_review_events_idempotency')
        batch_op.drop_index('ix_review_events_run_id')
        batch_op.drop_index('ix_review_events_package_id')
    op.drop_table('review_events')

    with op.batch_alter_table('run_records', schema=None) as batch_op:
        batch_op.drop_column('as_of_date')
        batch_op.drop_column('revision_number')
        batch_op.drop_column('parent_run_id')

    with op.batch_alter_table('tender_packages', schema=None) as batch_op:
        batch_op.drop_column('archive_outcomes')
        batch_op.drop_column('default_mode')
