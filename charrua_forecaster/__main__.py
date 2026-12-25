from charrua_forecaster.cli import main

if __name__ == "__main__":  # a guard, so worker processes started by the backtest do not run the program again
    raise SystemExit(main())
