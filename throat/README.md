# How a fluctuating black hole throat erases memory

**Paper:** [`throat_memory.pdf`](throat_memory.pdf) (35 pages, draft). Not peer reviewed; no outside expert has read it.

Can a system keep a memory forever when time itself fluctuates? The paper studies a particle that tunnels between two positions beside a black hole at zero temperature. In a classical geometry the hole can freeze the particle. With the quantum fluctuations of the long throat at the horizon it cannot: erasing the memory costs an amount set by the length of the throat, and a fluctuating throat has short cuts on every time scale.

## Where each result stands

| Result | Status |
|---|---|
| The cost of erasing the memory is the coupling times the throat length, minus a constant | derived, checked numerically |
| No frozen phase for a fixed random clock, at every coupling | proved |
| No frozen phase with back-reaction, for coupling below 3/2 and weak tunnelling | proved in Appendix A; checked only by an AI system |
| The memory follows the throat length and hardly depends on the time | simulation at coupling 3/2 |
| The same for coupling 3/2 and above, and for windows of fixed duration | open |
| A test in the SYK model | mixed: it does not confirm the effect where a classical hole freezes the particle |
| Part II (other horizons, gravitons, entropy) | partial results, several of them negative |

The effect needs a massless scalar field, which is not known to exist, and a cavity. It occurs at energies that cannot be observed.

## Programs

Python 3.10 or later with `numpy`, `scipy`, `matplotlib`, `mpmath`, and a C++ compiler. Run the figure scripts in this folder.

| File | Content |
|---|---|
| `figs_explain.py`, `fig_sim.py`, `fig_length.py`, `fig.py` | all figures and Table 1 |
| `simulation/gas.cpp` | path and tunnelling events together. Set `SW=3` for block flips; without them large sizes come out wrong |
| `simulation/gas_length.cpp` | the same, with the memory sorted by throat length |
| `simulation/quench.cpp` | events on a fixed random clock |
| `simulation/*.out` | the data behind the figures and the text |
| `checks/` | numerical checks of formulas, with their output |

Compile with `g++ -O3 -march=native -o gas gas.cpp`. The programs for the SYK test and for most of Part II are not included.
