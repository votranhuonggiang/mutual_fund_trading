Place fallback raw extracts here if QuestDB is not running.

Expected files:

- `active_mutual_fund_list.csv`
  Required columns: `name`, `fund_type`
- `mutual_fund_price.csv`
  Required columns: `symbol`, `close`, `timestamp`
- `vnindex.csv`
  Required columns: `symbol`, `close`, `timestamp`

The pipeline prefers the existing QuestDB adapter in `mutual_fund_analysis.py`.
If QuestDB at `http://localhost:9000` is unavailable, it automatically looks for these files.
