import sqlite3

def init_db():
    conn = sqlite3.connect("alerts.db")
    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT,
            timestamp TEXT
        )
    ''')

    conn.commit()
    conn.close()


def insert_alert(alert_type, timestamp):
    conn = sqlite3.connect("alerts.db")
    c = conn.cursor()

    c.execute("INSERT INTO alerts (type, timestamp) VALUES (?, ?)",
              (alert_type, timestamp))

    conn.commit()
    conn.close()