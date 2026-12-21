import argparse
import random
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--fail-rate", type=float, default=0.1)
    args = parser.parse_args()

    if random.random() < args.fail_rate:
        raise ConnectionError(f"{args.name}: data source is temporarily unavailable")
    time.sleep(1)
    print(f"{args.name}: done")


if __name__ == "__main__":
    main()
