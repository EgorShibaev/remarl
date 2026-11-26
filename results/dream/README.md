# Dream benchmark results

All values are computed in this work on frozen Dream-v0-Instruct-7B, using the APPLe task prompts and scorers. ReMaRL policies are trained separately for math/code and NFE8/16/32, for 32,768 accepted groups. There is no NFE4 or NFE64 ReMaRL training result in these tables.

`observations.json` contains completed operating points. `selected-cells.json` records the observations used in the four LaTeX benchmark tables. `verification.json` records table consistency checks. Historical source paths are relative identifiers; evaluation does not depend on these paths.

Fixed-budget rows use the stated NFE. Adaptive rows select the highest observed test score whose measured mean NFE does not exceed the column budget; ties favor fewer calls. Actual mean NFE is displayed below each adaptive score. These are observed score–budget frontiers, not scores from a decoder forced to use exactly the column budget. No points are interpolated.

ReMaRL and calibrated P2′ are the leading methods in our comparison at 8–32 calls on math and 8–16 calls on code.

## P2′ position temperature

[`p2-temperature.csv`](p2-temperature.csv) gives correct and total answers for every seed. The `train` rows are the seven-temperature selection sweep at eight calls. Each domain selected 0.25, with 75/256 correct on math and 57/256 on code. [`calibration-questions.csv`](calibration-questions.csv) lists the training question IDs in evaluation order and the indices used to seed their position draws.

The test rows include all seven temperatures at eight calls and the selected temperature at 8, 16, 32, 64, 128, and 256 calls on all four benchmarks. The CSV also includes the two measured four-call math points. The paper tables start at eight calls. Greedy position selection uses seed 101. Each stochastic setting averages seeds 101, 202, and 303.

See the [Dream instructions](../../docs/dream.md) for reproduction commands and the [baseline configs](../../configs/dream/baselines/) for the other methods.
