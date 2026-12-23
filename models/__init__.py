from pathlib import Path
if not all((Path(__file__).parent/"saved"/f"{n}.joblib").exists() for n in ("disease","heart")):
    from training.train import main
    main()
