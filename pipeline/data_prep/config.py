"""One place for everything that differs between datasets. Every script looks names up here,
so the SAME pipeline runs on both datasets (no copied scripts).

  raw          file name in pipeline/datasets/<dataset>/raw/ (and the fev config name)
  target       raw column holding units sold (renamed to y)
  store        column naming the store                          (rule 2: store closed)
  chain_group  product level checked chain-wide, across all stores (rule 3: not recorded / off shelf)
               Favorita: family (a product group); M5: item_id (a real item).
               On M5 the family-like level (dept_id) never has a chain-wide gap; whole ITEMS do.
  closed_days  MM-DD dates the whole chain is shut                 (rule 0)
               Favorita: Dec 25 + Jan 1 (96-100% of stores sell nothing).
               M5: Dec 25 only (chain sells 11-20 units vs ~34,000 normal); Jan 1 is open (64-96%).
"""
DATASETS = {
    "favorita": {"raw": "favorita_stores_1D", "target": "sales",
                 "store": "store_nbr", "chain_group": "family", "closed_days": ["12-25", "01-01"]},
    "m5":       {"raw": "m5_1D", "target": "target",
                 "store": "store_id", "chain_group": "item_id", "closed_days": ["12-25"]},
}


def get(name: str) -> dict:
    """Accept the short name ('m5') or the raw name ('m5_1D')."""
    for short, cfg in DATASETS.items():
        if name in (short, cfg["raw"]):
            return {"name": short, **cfg}
    raise ValueError(f"unknown dataset {name!r}; add it to pipeline/data_prep/config.py")
