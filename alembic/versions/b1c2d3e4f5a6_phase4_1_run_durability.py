"""phase4_1_run_durability

Revision ID: b1c2d3e4f5a6
Revises: 0acd3f20b35c
Create Date: 2026-12-15 15:35:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b1c2d3e4f5a6'
down_revision: Union[str, Sequence[str], None] = '0acd3f20b35c'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add Phase 4.1 run durability, lease, and idempotency columns."""
    with op.batch_alter_table('run_records', schema=None) as batch_op:
        batch_op.add_column(sa.Column('manifest_fingerprint', sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column('attempt_token', sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column('idempotency_key', sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column('error_code', sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column('lease_expires_at', sa.String(length=32), nullable=True))
        batch_op.create_index(
            'ix_run_records_pkg_idempotency',
            ['package_id', 'idempotency_key'],
            unique=True,
            sqlite_where=sa.text('idempotency_key IS NOT NULL'),
        )


def downgrade() -> None:
    """Remove Phase 4.1 run durability columns."""
    with op.batch_alter_table('run_records', schema=None) as batch_op:
        batch_op.drop_index('ix_run_records_pkg_idempotency')
        batch_op.drop_column('lease_expires_at')
        batch_op.drop_column('error_code')
        batch_op.drop_column('idempotency_key')
        batch_op.drop_column('attempt_token')
        batch_op.drop_column('manifest_fingerprint')
