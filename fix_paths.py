import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")

TARGETS = [
    "data/generate_data.py",
    "data/prepare_data.py",
    "ml/train_models.py",
    "ml/explain.py",
    "backend/db.py",
    "backend/main.py",
    "tests/test_e2e_smoke.py",
    "tests/test_api.py",
]

OLD_PREFIX = "/home/claude/intellibank"
OLD_SQLITE = "sqlite:////home/claude/intellibank"
NEW_SQLITE = f"sqlite:///{PROJECT_ROOT}"

patched = 0
for rel_path in TARGETS:
    full_path = os.path.join(PROJECT_ROOT, rel_path)
    if not os.path.exists(full_path):
        print(f"  (skip, not found) {rel_path}")
        continue
    with open(full_path, "r", encoding="utf-8") as f:
        content = f.read()

    original = content
    content = content.replace(OLD_SQLITE, NEW_SQLITE)
    content = content.replace(OLD_PREFIX, PROJECT_ROOT)

    if content != original:
        with open(full_path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  patched: {rel_path}")
        patched += 1
    else:
        print(f"  (no change needed) {rel_path}")

print(f"\nDone. Patched {patched} file(s). Project root detected as:\n  {PROJECT_ROOT}")
