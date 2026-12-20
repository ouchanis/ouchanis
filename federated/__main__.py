"""Run from repository root: python -m federated"""

from federated.orchestration.hfl_simulation import run_smoke_test


def main() -> None:
    result = run_smoke_test()
    print("HFL smoke test OK.")
    print("Report:", result["report_path"])


if __name__ == "__main__":
    main()
