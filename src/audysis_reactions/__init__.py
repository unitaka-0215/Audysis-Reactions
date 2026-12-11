from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parents[2] / ".env")


def main() -> None:
    print("Hello from audysis-reactions!")
