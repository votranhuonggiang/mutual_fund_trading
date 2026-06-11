from __future__ import annotations

import sys

from src.config import ResearchConfig
from src.research_pipeline import run_research


def main() -> None:
    config = ResearchConfig()
    try:
        artifacts = run_research(config)
    except Exception as exc:
        print(f"Research pipeline failed: {exc}")
        sys.exit(1)

    print("Research pipeline completed.")
    print(f"Report filename: {artifacts.research_report_path.name}")
    print(f"Performance summary rows: {len(artifacts.performance_summary)}")


if __name__ == "__main__":
    main()
