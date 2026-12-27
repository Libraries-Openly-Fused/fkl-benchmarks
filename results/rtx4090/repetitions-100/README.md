# The printed results as means of 100 repetitions: the windows of the RTX 4090 and the RTX 5050

Five starts of every program with 20 repetitions each, every single value in `<program>_repetitions.csv` (`common/repetitions_csv.h`). The numbers of the
paper come from these files with `scripts/repetitions_tables.py`. This folder holds the scripts of the two windows; the records come after the windows.

| file in `scripts-used/` | what it is |
|---|---|
| `window.in.sh` | the window script of both cards, with `@NAMES@` for what differs |
| `make_window.py` | writes the four scripts from it: official and rehearsal, RTX 4090 and RTX 5050, and the manifest of the files that they check |
| `functions.sh` | the guard functions of the official attention window of 2026-12-26, unchanged |
| `check_run.py` | is a run complete? The window stops at the first one that is not |
| `e19_sweep.sh` | E19's 16 processes, one per number of crops |
| `assemble.sh` | the clean checkout of main, the builds, the lists and the scripts |
| `mock_tests.sh`, `mockkit/` | the tests of the scripts with stubs, no GPU; `mock-tests-*.txt` are their results |

The official runs are in `timed/<program>/run1` to `run5`. The rehearsal is a window folder of its own: the official commands once in `timed/<program>/run1`,
and on the RTX 4090 also E4, E19 and E20 with every row timed alone, in `both/<program>/both`.

Order: programs that belong together stay together (attention; the cross-library table; the others). The order of these groups and the order inside
them change from start to start. No nsys and no ncu.
