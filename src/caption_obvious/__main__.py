import sys


def main() -> None:
	if len(sys.argv) > 1 and sys.argv[1] == "transcribe":
		from .cli import main as cli_main
		raise SystemExit(cli_main(sys.argv[2:]))
	from .app import main as app_main
	app_main()


if __name__ == "__main__":
	main()
