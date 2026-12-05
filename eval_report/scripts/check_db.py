"""Quick DB state check."""
import sqlite3, json

c = sqlite3.connect("doclens.db")
c.row_factory = sqlite3.Row

tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
print("Tables:", tables)

for t in tables:
    cnt = c.execute(f"SELECT count(*) FROM [{t}]").fetchone()[0]
    print(f"  {t}: {cnt} rows")

# Show invoice data
print("\n--- Invoices ---")
for r in c.execute("SELECT * FROM invoices"):
    print(dict(r))

print("\n--- Line Items ---")
for r in c.execute("SELECT * FROM invoice_line_items"):
    print(dict(r))

print("\n--- Report Metrics ---")
for r in c.execute("SELECT * FROM report_metrics"):
    print(dict(r))

print("\n--- Documents ---")
for r in c.execute("SELECT id, filename, doc_type, status, total_pages FROM documents"):
    print(dict(r))

c.close()
