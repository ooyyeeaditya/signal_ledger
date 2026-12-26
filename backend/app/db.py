from pathlib import Path
import os, sqlite3
from contextlib import contextmanager

DB=Path(os.getenv("SIGNALLEDGER_DB",str(Path(__file__).resolve().parents[2]/"data/signal.sqlite3")))

@contextmanager
def connect():
    DB.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(DB,timeout=10)
    c.row_factory=sqlite3.Row
    try:
        with c: yield c
    finally: c.close()

def init():
    with connect() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS tx (
          transaction_id TEXT PRIMARY KEY, account_id TEXT NOT NULL, device_id TEXT NOT NULL,
          destination_id TEXT NOT NULL, amount_usd REAL NOT NULL, account_age_days INTEGER NOT NULL,
          attempts_24h INTEGER NOT NULL, failed_attempts_24h INTEGER NOT NULL,
          address_mismatch INTEGER NOT NULL, created_at TEXT NOT NULL,
          source TEXT NOT NULL, disposition TEXT NOT NULL DEFAULT 'Open',
          note TEXT NOT NULL DEFAULT '', reviewed_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_tx_device ON tx(source,device_id);
        CREATE INDEX IF NOT EXISTS idx_tx_destination ON tx(source,destination_id);
        CREATE INDEX IF NOT EXISTS idx_tx_account ON tx(source,account_id);
        CREATE TABLE IF NOT EXISTS audit (
          id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT NOT NULL,
          disposition TEXT NOT NULL,note TEXT NOT NULL, created_at TEXT NOT NULL
        );
        """)
        if not c.execute("SELECT 1 FROM tx WHERE source='demo' LIMIT 1").fetchone():
            raw=[
                ("SL-1042","A-01","D-08","P-01",1240,4,13,7,1),
                ("SL-1041","A-02","D-08","P-01",890,9,10,6,1),
                ("SL-1040","A-03","D-08","P-01",479,18,9,4,1),
                ("SL-1039","A-04","D-08","P-02",139,120,3,1,0),
                ("SL-1038","A-05","D-08","P-03",740,43,8,4,0),
                ("SL-1037","A-06","D-06","P-01",321,42,7,3,1),
                ("SL-1036","A-07","D-07","P-04",79,433,2,0,0),
                ("SL-1035","A-08","D-09","P-05",224,3,5,2,0),
                ("SL-1034","A-09","D-10","P-06",49,760,1,0,0),
                ("SL-1033","A-10","D-11","P-07",115,300,3,0,0),
                ("SL-1032","A-11","D-12","P-08",960,11,8,3,1),
                ("SL-1031","A-12","D-13","P-09",56,1000,2,0,0),
                ("SL-1030","A-13","D-14","P-10",215,88,4,1,1),
                ("SL-1029","A-14","D-15","P-11",35,220,1,0,0),
                ("SL-1028","A-15","D-16","P-12",320,58,6,2,0),
                ("SL-1027","A-16","D-17","P-13",75,170,1,0,0),
                ("SL-1026","A-17","D-18","P-14",182,12,6,2,1),
                ("SL-1025","A-18","D-19","P-15",28,1400,1,0,0)]
            c.executemany("INSERT INTO tx(transaction_id,account_id,device_id,destination_id,amount_usd,account_age_days,attempts_24h,failed_attempts_24h,address_mismatch,created_at,source) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                          [(*r,f"2026-01-15T{15-i//4:02d}:{(55-i*7)%60:02d}:00Z","demo") for i,r in enumerate(raw)])

def rows(source):
    with connect() as c:
        return [dict(r) for r in c.execute("""
        WITH devices AS (SELECT device_id,COUNT(DISTINCT account_id) n FROM tx WHERE source=? GROUP BY device_id),
        destinations AS (SELECT destination_id,COUNT(DISTINCT account_id) n FROM tx WHERE source=? GROUP BY destination_id)
        SELECT tx.*,devices.n AS shared_device_accounts,destinations.n AS shared_destination_accounts
        FROM tx JOIN devices USING (device_id) JOIN destinations USING (destination_id)
        WHERE source=? ORDER BY created_at DESC,transaction_id DESC
        """,(source,source,source))]
