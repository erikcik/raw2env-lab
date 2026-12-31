"""Small generated SQLite inputs for the offline smoke demo."""
import random
import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    name: str
    table: str
    group: str          # text column
    values: tuple       # values of the text column
    measures: tuple     # two numeric columns


BUILD = (
    Source("shop", "orders", "region", ("north", "south", "east"), ("amount", "quantity")),
    Source("library", "loans", "branch", ("central", "harbour", "hill"), ("fee", "days")),
    Source("gym", "bookings", "studio", ("red", "blue", "green"), ("price", "minutes")),
)
HELDOUT = (
    Source("clinic", "visits", "city", ("avon", "brook", "crest"), ("cost", "duration")),
    Source("farm", "harvests", "field", ("upper", "lower", "river"), ("weight", "hours")),
)


def database(source: Source, seed: int) -> tuple[bytes, bytes]:
    """Return (original, perturbed) database images. The perturbed copy has different rows."""
    images = []
    for copy in ("original", "perturbed"):
        rng = random.Random(f"{source.name}:{seed}:{copy}")
        con = sqlite3.connect(":memory:")
        a, b = source.measures
        con.execute(f"CREATE TABLE {source.table} (id INTEGER PRIMARY KEY, {source.group} TEXT, {a} INTEGER, {b} INTEGER)")
        rows = [(None, value, rng.randint(1, 500), rng.randint(1, 90))
                for value in source.values for _ in range(rng.randint(4, 12))]
        con.executemany(f"INSERT INTO {source.table} VALUES (?,?,?,?)", rows)
        con.commit()
        images.append(con.serialize())
        con.close()
    return images[0], images[1]
