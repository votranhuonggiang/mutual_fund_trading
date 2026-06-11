import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

QUEST_DB_URL = os.environ.get("QUEST_DB_URL", "http://localhost:9000")
QUESTDB_USERNAME = os.getenv("QUESTDB_USERNAME")
QUESTDB_PASSWORD = os.getenv("QUESTDB_PASSWORD")
AUTH = (
    (QUESTDB_USERNAME, QUESTDB_PASSWORD)
    if QUESTDB_USERNAME and QUESTDB_PASSWORD
    else None
)
def query_questdb(sql_query: str) -> pd.DataFrame:
    """Execute a SQL query against QuestDB and return a DataFrame."""
    try:
        response = requests.get(
            f"{QUEST_DB_URL}/exec",
            params={"query": sql_query},
            auth=AUTH,
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        if "dataset" not in payload or "columns" not in payload:
            raise ValueError(f"Unexpected QuestDB payload: {payload}")

        return pd.DataFrame(
            payload["dataset"],
            columns=[column["name"] for column in payload["columns"]],
        )
    except Exception as exc:
        raise RuntimeError(f"QuestDB query failed: {exc}\nSQL: {sql_query}") from exc

def active_mutual_fund_list():
    sql_query = """
        select distinct symbol, name, fund_type
        from raw_mutual_fund_general
        where fund_type ='Quỹ cổ phiếu'
    """
    return query_questdb(sql_query)

def mutual_fund_price():
    sql_query = """
select symbol, close, timestamp from raw_mutual_fund_eod where timestamp >'2016-01-01' 
    """
    return query_questdb(sql_query)

def vnindex():
    sql_query = """
        select symbol, close, timestamp
        from raw_eod
        where timestamp >'2016-01-01'
          and symbol = 'VNINDEX'
    """
    return query_questdb(sql_query)


