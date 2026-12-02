"""Initial schema for a fresh Compose volume."""
from sqlalchemy import inspect, text

from src.models.account import Account
from src.models.audit import Event
from src.models.dataset import Dataset
from src.models.review import Review
from src.models.run import Run

SCHEMA = (Account, Dataset, Run, Review, Event)


def migrate(engine):
    tables = [model.__table__ for model in SCHEMA]
    Account.metadata.create_all(engine, tables=tables)
    columns = {column["name"] for column in inspect(engine).get_columns(Run.__tablename__)}
    if "dataset_checksum" not in columns:
        with engine.begin() as db:
            db.execute(text("ALTER TABLE runs ADD COLUMN dataset_checksum VARCHAR(64) NULL"))
            db.execute(text(
                "UPDATE runs SET dataset_checksum = "
                "(SELECT checksum FROM datasets WHERE datasets.id = runs.dataset_id) "
                "WHERE dataset_checksum IS NULL"
            ))
