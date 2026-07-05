import argparse
from lib.search_utils import load_golden_data
def main() -> None:
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
      type=int,
      default=5,
      help="Number of results to evaluate (k for precision@k, recall@k)",
  )

    args = parser.parse_args()
    limit = args.limit

    data = load_golden_data()


 if __name__ == "__main__":
     main()
